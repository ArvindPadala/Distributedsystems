"""
AWS S3 Utilities for Power Grid Data Storage
Handles data storage and retrieval from S3 (with local fallback for free tier)
"""

import boto3
import pandas as pd
import json
import os
from pathlib import Path
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PowerGridStorage:
    """Storage utilities for power grid data"""
    
    def __init__(self, config_path='config/config.yaml', use_local_fallback=True):
        """
        Initialize storage client
        
        Args:
            config_path: Path to configuration file
            use_local_fallback: Use local storage if S3 credentials not available
        """
        import yaml
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        aws_config = self.config.get('aws', {})
        self.bucket_name = aws_config.get('s3_bucket', 'power-grid-data')
        self.region = aws_config.get('region', 'us-east-1')
        
        self.use_local_fallback = use_local_fallback
        self.local_storage_path = Path('./data/storage')
        self.local_storage_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize S3 client if credentials available
        self.s3_client = None
        try:
            access_key = aws_config.get('access_key_id') or os.getenv('AWS_ACCESS_KEY_ID')
            secret_key = aws_config.get('secret_access_key') or os.getenv('AWS_SECRET_ACCESS_KEY')
            
            if access_key and secret_key:
                self.s3_client = boto3.client(
                    's3',
                    aws_access_key_id=access_key,
                    aws_secret_access_key=secret_key,
                    region_name=self.region
                )
                logger.info("S3 client initialized")
            else:
                logger.warning("AWS credentials not found, using local storage")
                self.s3_client = None
        except Exception as e:
            logger.warning(f"Failed to initialize S3 client: {e}, using local storage")
            self.s3_client = None
    
    def save_dataframe(self, df: pd.DataFrame, key: str, format: str = 'parquet'):
        """
        Save DataFrame to storage
        
        Args:
            df: DataFrame to save
            key: Storage key/path
            format: File format ('parquet', 'csv', 'json')
        """
        if self.s3_client:
            try:
                if format == 'parquet':
                    buffer = df.to_parquet(index=False)
                    self.s3_client.put_object(
                        Bucket=self.bucket_name,
                        Key=f"{key}.parquet",
                        Body=buffer
                    )
                elif format == 'csv':
                    buffer = df.to_csv(index=False).encode('utf-8')
                    self.s3_client.put_object(
                        Bucket=self.bucket_name,
                        Key=f"{key}.csv",
                        Body=buffer
                    )
                elif format == 'json':
                    buffer = json.dumps(df.to_dict('records')).encode('utf-8')
                    self.s3_client.put_object(
                        Bucket=self.bucket_name,
                        Key=f"{key}.json",
                        Body=buffer
                    )
                logger.info(f"Data saved to S3: {key}.{format}")
                return True
            except Exception as e:
                logger.error(f"Failed to save to S3: {e}")
                if not self.use_local_fallback:
                    raise
        
        # Local fallback
        local_path = self.local_storage_path / f"{key}.{format}"
        if format == 'parquet':
            df.to_parquet(local_path, index=False)
        elif format == 'csv':
            df.to_csv(local_path, index=False)
        elif format == 'json':
            df.to_json(local_path, orient='records', indent=2)
        
        logger.info(f"Data saved locally: {local_path}")
        return True
    
    def load_dataframe(self, key: str, format: str = 'parquet') -> Optional[pd.DataFrame]:
        """
        Load DataFrame from storage
        
        Args:
            key: Storage key/path
            format: File format ('parquet', 'csv', 'json')
            
        Returns:
            DataFrame or None if not found
        """
        if self.s3_client:
            try:
                obj_key = f"{key}.{format}"
                response = self.s3_client.get_object(
                    Bucket=self.bucket_name,
                    Key=obj_key
                )
                
                if format == 'parquet':
                    import io
                    df = pd.read_parquet(io.BytesIO(response['Body'].read()))
                elif format == 'csv':
                    import io
                    df = pd.read_csv(io.BytesIO(response['Body'].read()))
                elif format == 'json':
                    import io
                    df = pd.read_json(io.BytesIO(response['Body'].read()))
                
                logger.info(f"Data loaded from S3: {obj_key}")
                return df
            except Exception as e:
                logger.warning(f"Failed to load from S3: {e}, trying local storage")
        
        # Local fallback
        local_path = self.local_storage_path / f"{key}.{format}"
        if local_path.exists():
            if format == 'parquet':
                df = pd.read_parquet(local_path)
            elif format == 'csv':
                df = pd.read_csv(local_path)
            elif format == 'json':
                df = pd.read_json(local_path)
            
            logger.info(f"Data loaded from local storage: {local_path}")
            return df
        
        logger.warning(f"Data not found: {key}.{format}")
        return None
    
    def list_keys(self, prefix: str = '') -> List[str]:
        """
        List all keys with given prefix
        
        Args:
            prefix: Key prefix to filter
            
        Returns:
            List of keys
        """
        if self.s3_client:
            try:
                response = self.s3_client.list_objects_v2(
                    Bucket=self.bucket_name,
                    Prefix=prefix
                )
                keys = [obj['Key'] for obj in response.get('Contents', [])]
                return keys
            except Exception as e:
                logger.warning(f"Failed to list S3 keys: {e}")
        
        # Local fallback
        local_path = self.local_storage_path / prefix
        if local_path.exists() and local_path.is_dir():
            keys = [str(f.relative_to(self.local_storage_path)) for f in local_path.rglob('*') if f.is_file()]
            return keys
        
        return []
    
    def delete_data(self, key: str):
        """
        Delete data from storage
        
        Args:
            key: Storage key/path
        """
        if self.s3_client:
            try:
                # Try different formats
                for fmt in ['parquet', 'csv', 'json']:
                    try:
                        self.s3_client.delete_object(
                            Bucket=self.bucket_name,
                            Key=f"{key}.{fmt}"
                        )
                    except:
                        pass
                logger.info(f"Data deleted from S3: {key}")
            except Exception as e:
                logger.error(f"Failed to delete from S3: {e}")
        
        # Local fallback
        for fmt in ['parquet', 'csv', 'json']:
            local_path = self.local_storage_path / f"{key}.{fmt}"
            if local_path.exists():
                local_path.unlink()
                logger.info(f"Data deleted from local storage: {local_path}")


if __name__ == "__main__":
    # Test storage utilities
    storage = PowerGridStorage()
    
    # Create test data
    import numpy as np
    test_df = pd.DataFrame({
        'sensor_id': range(10),
        'value': np.random.randn(10)
    })
    
    # Save and load
    storage.save_dataframe(test_df, 'test_data', format='parquet')
    loaded_df = storage.load_dataframe('test_data', format='parquet')
    
    print("Test DataFrame:")
    print(loaded_df)

