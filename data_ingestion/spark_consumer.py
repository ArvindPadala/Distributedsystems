"""
Spark Streaming Consumer for Power Grid Sensor Data
Processes real-time data from Kafka using Spark Streaming
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, window, avg, max as spark_max, min as spark_min
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, BooleanType, TimestampType
)
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PowerGridSparkConsumer:
    """Spark Streaming consumer for power grid sensor data"""
    
    def __init__(self, config_path='config/config.yaml'):
        """
        Initialize Spark Streaming consumer
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        kafka_config = self.config['kafka']
        spark_config = self.config['spark']
        
        # Create Spark session
        self.spark = SparkSession.builder \
            .appName(spark_config['app_name']) \
            .master(spark_config['master']) \
            .config("spark.sql.streaming.checkpointLocation", spark_config['checkpoint_location']) \
            .getOrCreate()
        
        self.spark.sparkContext.setLogLevel("WARN")
        
        # Define schema for sensor data
        self.schema = StructType([
            StructField("sensor_id", StringType(), True),
            StructField("timestamp", StringType(), True),
            StructField("voltage", DoubleType(), True),
            StructField("current", DoubleType(), True),
            StructField("temperature", DoubleType(), True),
            StructField("vibration", DoubleType(), True),
            StructField("power_output", DoubleType(), True),
            StructField("frequency", DoubleType(), True),
            StructField("is_anomalous", BooleanType(), True),
            StructField("anomaly_type", StringType(), True)
        ])
        
        self.kafka_config = kafka_config
        self.batch_interval = spark_config['batch_interval']
        
        logger.info("Spark Streaming consumer initialized")
    
    def create_stream(self):
        """Create Kafka stream"""
        df = self.spark \
            .readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", self.kafka_config['bootstrap_servers']) \
            .option("subscribe", self.kafka_config['topic']) \
            .option("startingOffsets", self.kafka_config['auto_offset_reset']) \
            .option("kafka.consumer.group.id", self.kafka_config['consumer_group']) \
            .load()
        
        # Parse JSON values
        parsed_df = df.select(
            col("key").cast("string").alias("sensor_id"),
            from_json(col("value").cast("string"), self.schema).alias("data")
        ).select("sensor_id", "data.*")
        
        return parsed_df
    
    def process_stream(self, stream_df, output_mode="append"):
        """
        Process the stream with aggregations and windowing
        
        Args:
            stream_df: Input stream DataFrame
            output_mode: Output mode for streaming query
        """
        # Add windowing for time-based aggregations
        windowed_df = stream_df \
            .withWatermark("timestamp", "1 minute") \
            .groupBy(
                window(col("timestamp"), f"{self.batch_interval * 2} seconds", f"{self.batch_interval} seconds"),
                col("sensor_id")
            ) \
            .agg(
                avg("voltage").alias("avg_voltage"),
                avg("current").alias("avg_current"),
                avg("temperature").alias("avg_temperature"),
                avg("vibration").alias("avg_vibration"),
                avg("power_output").alias("avg_power_output"),
                avg("frequency").alias("avg_frequency"),
                spark_max("is_anomalous").alias("has_anomaly"),
                spark_max("temperature").alias("max_temperature"),
                spark_min("voltage").alias("min_voltage")
            )
        
        return windowed_df
    
    def start_streaming(self, output_path=None, console_output=True):
        """
        Start streaming query
        
        Args:
            output_path: Path to write streaming output (optional)
            console_output: Whether to print to console
        """
        logger.info("Starting Spark Streaming query...")
        
        stream_df = self.create_stream()
        processed_df = self.process_stream(stream_df)
        
        # Configure query
        query = None
        
        if console_output:
            # Output to console
            query = processed_df \
                .writeStream \
                .outputMode("update") \
                .format("console") \
                .option("truncate", "false") \
                .trigger(processingTime=f'{self.batch_interval} seconds') \
                .start()
        
        elif output_path:
            # Output to file (for storage)
            query = processed_df \
                .writeStream \
                .outputMode("append") \
                .format("parquet") \
                .option("path", output_path) \
                .option("checkpointLocation", f"{output_path}/checkpoint") \
                .trigger(processingTime=f'{self.batch_interval} seconds') \
                .start()
        
        if query:
            query.awaitTermination()
    
    def stop(self):
        """Stop Spark session"""
        self.spark.stop()
        logger.info("Spark session stopped")


def main():
    """Main entry point"""
    import sys
    
    consumer = PowerGridSparkConsumer()
    
    try:
        # Check for output path argument
        output_path = sys.argv[1] if len(sys.argv) > 1 else None
        consumer.start_streaming(output_path=output_path, console_output=(output_path is None))
    except KeyboardInterrupt:
        logger.info("Stopping Spark Streaming...")
    finally:
        consumer.stop()


if __name__ == "__main__":
    main()

