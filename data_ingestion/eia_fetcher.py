"""
EIA API Data Fetcher
Fetches historical and real-time electricity demand data from the US EIA API
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EIADataFetcher:
    """Fetches CAISO power grid data (Demand + Renewable Generation) from the EIA API"""
    
    def __init__(self, api_key=None, region="CISO"):
        """
        Initialize the EIA fetcher
        
        Args:
            api_key: EIA API key. If None, checks environment variable EIA_API_KEY.
            region: The balancing authority or region code (default CISO - California)
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("EIA_API_KEY")
        if not self.api_key:
            raise ValueError("EIA_API_KEY is not set.")
            
        self.region = region
        
        # Keep an internal index for simulating streaming if needed
        self.streaming_index = 0
        self.cached_stream_data = []

    def fetch_data(self, start_time, end_time):
        """
        Fetch data between two timestamps
        """
        # Format for EIA: YYYY-MM-DDTHH (Hourly)
        start_str = start_time.strftime("%Y-%m-%dT%H")
        end_str = end_time.strftime("%Y-%m-%dT%H")
        
        # Fetch Demand
        demand_url = (
            f"https://api.eia.gov/v2/electricity/rto/region-data/data/?api_key={self.api_key}&frequency=hourly&data[0]=value"
            f"&facets[respondent][]={self.region}&facets[type][]=D"
            f"&start={start_str}&end={end_str}"
            f"&sort[0][column]=period&sort[0][direction]=desc"
        )
        
        # Fetch Generation by Source
        gen_url = (
            f"https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/?api_key={self.api_key}&frequency=hourly&data[0]=value"
            f"&facets[respondent][]={self.region}"
            f"&start={start_str}&end={end_str}"
            f"&sort[0][column]=period&sort[0][direction]=desc"
        )
        
        try:
            # 1. Process Demand
            d_resp = requests.get(demand_url, timeout=15)
            d_resp.raise_for_status()
            target_data = d_resp.json().get("response", {}).get("data", [])
            df_dem = pd.DataFrame(target_data)
            
            if df_dem.empty:
                logger.warning(f"No demand data returned for period {start_str} to {end_str}")
                return pd.DataFrame()
                
            df_dem = df_dem[['period', 'value']].rename(columns={'value': 'demand'})
            
            # 2. Process Generation (Solar + Wind)
            g_resp = requests.get(gen_url, timeout=15)
            g_resp.raise_for_status()
            gen_data = g_resp.json().get("response", {}).get("data", [])
            df_gen = pd.DataFrame(gen_data)
            
            if df_gen.empty:
                logger.warning(f"No generation data returned for period {start_str} to {end_str}")
                return pd.DataFrame()
                
            # Filter for Solar and Wind
            df_renew = df_gen[df_gen['fueltype'].isin(['SUN', 'WND'])].copy()
            df_renew['value'] = pd.to_numeric(df_renew['value'], errors='coerce').fillna(0)
            
            # Sum SUN + WND per period
            df_renew_agg = df_renew.groupby('period')['value'].sum().reset_index()
            df_renew_agg = df_renew_agg.rename(columns={'value': 'renewable_generation'})
            
            # 3. Merge
            df = pd.merge(df_dem, df_renew_agg, on='period', how='left')
            df['renewable_generation'] = df['renewable_generation'].fillna(0)
            
            # Format timestamp
            df = df.rename(columns={'period': 'timestamp'})
            df['timestamp'] = pd.to_datetime(df['timestamp'], format="%Y-%m-%dT%H")
            df['demand'] = pd.to_numeric(df['demand'], errors='coerce')
            
            # Calculate Net Load
            df['net_load'] = df['demand'] - df['renewable_generation']
            
            # Sort chronologically
            df = df.sort_values('timestamp').reset_index(drop=True)
            df['sensor_id'] = self.region
            
            # Fill missing values
            df['demand'] = df['demand'].bfill().ffill()
            df['renewable_generation'] = df['renewable_generation'].bfill().ffill()
            df['net_load'] = df['net_load'].bfill().ffill()
            
            return df
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTPError fetching EIA data: {e} - Response: {e.response.text}")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Failed to fetch data from EIA API: {e}")
            return pd.DataFrame()

    def fetch_historical_data(self, days=30):
        """Fetch historical data for training models"""
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=days)
        logger.info(f"Fetching historical data from {start_time.date()} to {end_time.date()}")
        return self.fetch_data(start_time, end_time)

    def fetch_latest_data(self, hours=24):
        """Fetch the most recent data"""
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours)
        return self.fetch_data(start_time, end_time)

    def generate_batch(self, num_points=1):
        """
        Mocks the original generate_batch interface by streaming historical values.
        Since EIA updates hourly, we will stream the last 24 hours sequentially for 
        demo purposes so the charts animate smoothly.
        """
        if not hasattr(self, 'cached_stream_data') or not self.cached_stream_data:
            df = self.fetch_latest_data(hours=100)
            if not df.empty:
                # Add anomaly flags so the structure matches what downstream expects
                df['is_anomalous'] = False
                df['anomaly_type'] = None
                self.cached_stream_data = df.to_dict('records')
            else:
                return []
                
        # Get points sequentially
        batch = []
        for _ in range(num_points):
            if self.streaming_index >= len(self.cached_stream_data):
                self.streaming_index = 0  # Loop back
            
            # To simulate moving forward in real time, modify the timestamp
            point = self.cached_stream_data[self.streaming_index].copy()
            # If we've looped, we update it to "now"
            point['timestamp'] = datetime.now().isoformat()
            
            # Random occasional mock anomaly since real power grids rarely fail
            # Just to trigger the dashboard's anomaly detection UI
            import random
            if random.random() < 0.05:
                # Simulate a massive demand spike anomaly
                point['demand'] = point['demand'] * 1.5
                point['is_anomalous'] = True
                point['anomaly_type'] = "demand_spike"
            
            batch.append(point)
            self.streaming_index += 1
            
        return batch

    def to_dataframe(self, batch):
        """Convert batch to pandas DataFrame"""
        return pd.DataFrame(batch)

if __name__ == "__main__":
    fetcher = EIADataFetcher()
    print("Testing latest fetch...")
    df = fetcher.fetch_latest_data(hours=5)
    print(df.head())
    
    print("\nTesting generate_batch()...")
    batch = fetcher.generate_batch(num_points=2)
    print(batch)
