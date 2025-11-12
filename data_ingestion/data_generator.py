"""
Power Grid Sensor Data Generator
Simulates realistic power grid sensor data with optional anomalies
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import random


class PowerGridDataGenerator:
    """Generates simulated power grid sensor data"""
    
    def __init__(self, num_sensors=10, anomaly_probability=0.05):
        """
        Initialize data generator
        
        Args:
            num_sensors: Number of power grid sensors
            anomaly_probability: Probability of generating anomalous data
        """
        self.num_sensors = num_sensors
        self.anomaly_probability = anomaly_probability
        
        # Normal operating ranges for power grid sensors
        self.normal_ranges = {
            'voltage': (220, 240),  # Volts
            'current': (50, 100),   # Amperes
            'temperature': (40, 80),  # Celsius
            'vibration': (0.1, 2.0),  # mm/s
            'power_output': (10, 20),  # MW
            'frequency': (49.8, 50.2)  # Hz
        }
        
        # Initialize sensor states
        self.sensor_states = {}
        for i in range(num_sensors):
            self.sensor_states[i] = {
                'voltage': np.random.uniform(220, 240),
                'current': np.random.uniform(50, 100),
                'temperature': np.random.uniform(40, 80),
                'vibration': np.random.uniform(0.1, 2.0),
                'power_output': np.random.uniform(10, 20),
                'frequency': np.random.uniform(49.8, 50.2),
                'is_anomalous': False
            }
    
    def generate_data_point(self, sensor_id):
        """
        Generate a single data point for a sensor
        
        Args:
            sensor_id: ID of the sensor
            
        Returns:
            Dictionary containing sensor data
        """
        state = self.sensor_states[sensor_id]
        
        # Determine if this is an anomalous reading
        is_anomalous = np.random.random() < self.anomaly_probability
        
        if is_anomalous:
            # Generate anomalous data
            data = {
                'sensor_id': sensor_id,
                'timestamp': datetime.now().isoformat(),
                'voltage': np.random.uniform(180, 280),  # Out of normal range
                'current': np.random.uniform(20, 150),
                'temperature': np.random.uniform(20, 120),
                'vibration': np.random.uniform(0, 10),
                'power_output': np.random.uniform(5, 30),
                'frequency': np.random.uniform(48, 52),
                'is_anomalous': True,
                'anomaly_type': random.choice(['voltage_spike', 'overheating', 'vibration_fault', 'frequency_drift'])
            }
        else:
            # Generate normal data with small variations
            data = {
                'sensor_id': sensor_id,
                'timestamp': datetime.now().isoformat(),
                'voltage': state['voltage'] + np.random.normal(0, 2),
                'current': max(0, state['current'] + np.random.normal(0, 5)),
                'temperature': max(0, state['temperature'] + np.random.normal(0, 1)),
                'vibration': max(0, state['vibration'] + np.random.normal(0, 0.1)),
                'power_output': max(0, state['power_output'] + np.random.normal(0, 0.5)),
                'frequency': state['frequency'] + np.random.normal(0, 0.05),
                'is_anomalous': False,
                'anomaly_type': None
            }
            
            # Update state with slight drift
            for key in ['voltage', 'current', 'temperature', 'vibration', 'power_output', 'frequency']:
                state[key] = data[key]
        
        return data
    
    def generate_batch(self, num_points=None):
        """
        Generate a batch of data points from all sensors
        
        Args:
            num_points: Number of points per sensor (default: 1)
            
        Returns:
            List of data dictionaries
        """
        if num_points is None:
            num_points = 1
        
        batch = []
        for _ in range(num_points):
            for sensor_id in range(self.num_sensors):
                batch.append(self.generate_data_point(sensor_id))
        
        return batch
    
    def to_json(self, data_point):
        """Convert data point to JSON string"""
        return json.dumps(data_point)
    
    def to_dataframe(self, batch):
        """Convert batch to pandas DataFrame"""
        return pd.DataFrame(batch)


if __name__ == "__main__":
    # Test the data generator
    generator = PowerGridDataGenerator(num_sensors=5, anomaly_probability=0.1)
    
    print("Generating sample data...")
    batch = generator.generate_batch(num_points=10)
    df = generator.to_dataframe(batch)
    
    print("\nSample Data:")
    print(df.head())
    print(f"\nAnomaly Rate: {df['is_anomalous'].mean():.2%}")


