"""
Kafka Producer for Power Grid Sensor Data
Streams simulated sensor data to Kafka topic
"""

import json
import time
import yaml
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kafka import KafkaProducer
from kafka.errors import KafkaError
from data_ingestion.data_generator import PowerGridDataGenerator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PowerGridKafkaProducer:
    """Kafka producer for power grid sensor data"""
    
    def __init__(self, config_path='config/config.yaml'):
        """
        Initialize Kafka producer
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        kafka_config = self.config['kafka']
        data_config = self.config['data_generator']
        
        # Initialize Kafka producer
        self.producer = KafkaProducer(
            bootstrap_servers=kafka_config['bootstrap_servers'],
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: str(k).encode('utf-8') if k else None,
            acks='all',  # Wait for all replicas
            retries=3,
            max_in_flight_requests_per_connection=1
        )
        
        self.topic = kafka_config['topic']
        
        # Initialize data generator
        self.data_generator = PowerGridDataGenerator(
            num_sensors=data_config['num_sensors'],
            anomaly_probability=data_config['anomaly_probability']
        )
        
        self.update_interval = data_config['update_interval']
        
        logger.info(f"Kafka Producer initialized for topic: {self.topic}")
    
    def send_data(self, data_point):
        """
        Send a single data point to Kafka
        
        Args:
            data_point: Dictionary containing sensor data
        """
        try:
            sensor_id = data_point['sensor_id']
            future = self.producer.send(
                self.topic,
                key=sensor_id,
                value=data_point
            )
            
            # Optional: wait for acknowledgment
            # record_metadata = future.get(timeout=10)
            # logger.debug(f"Sent to partition {record_metadata.partition}, offset {record_metadata.offset}")
            
        except KafkaError as e:
            logger.error(f"Failed to send message: {e}")
    
    def stream_data(self, duration=None):
        """
        Continuously stream data to Kafka
        
        Args:
            duration: Duration in seconds to stream (None for infinite)
        """
        logger.info(f"Starting data stream to topic: {self.topic}")
        start_time = time.time()
        message_count = 0
        
        try:
            while True:
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Generate and send data from all sensors
                batch = self.data_generator.generate_batch()
                
                for data_point in batch:
                    self.send_data(data_point)
                    message_count += 1
                
                # Log progress periodically
                if message_count % 100 == 0:
                    logger.info(f"Sent {message_count} messages")
                
                time.sleep(self.update_interval)
                
        except KeyboardInterrupt:
            logger.info("Stopping data stream...")
        finally:
            self.producer.flush()
            self.producer.close()
            logger.info(f"Streaming stopped. Total messages sent: {message_count}")


def main():
    """Main entry point"""
    producer = PowerGridKafkaProducer()
    producer.stream_data()


if __name__ == "__main__":
    main()


