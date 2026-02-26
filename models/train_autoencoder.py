"""
Training Script for Autoencoder Anomaly Detection Model
Trains the model and logs to MLflow
"""

import sys
import os
import yaml
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.pytorch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.autoencoder import AnomalyDetector
from storage.s3_utils import PowerGridStorage
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_training_data(config_path='config/config.yaml', fetch_new=True):
    """
    Load training data
    
    Args:
        config_path: Path to configuration file
        fetch_new: Whether to fetch new historical data if real data not available
        
    Returns:
        DataFrame with training data
    """
    storage = PowerGridStorage(config_path=config_path)
    
    # Try to load from storage
    df = storage.load_dataframe('eia_training_data', format='parquet')
    
    if df is None and fetch_new:
        logger.info("No training data found, fetching historical EIA data...")
        from data_ingestion.eia_fetcher import EIADataFetcher
        
        # Fetch 90 days of historical data for robust training
        fetcher = EIADataFetcher()
        df = fetcher.fetch_historical_data(days=90)
        
        if not df.empty:
            # Save for future use
            storage.save_dataframe(df, 'eia_training_data', format='parquet')
            logger.info(f"Fetched and saved {len(df)} historical samples")
        else:
            logger.error("Failed to fetch historical data")
    
    return df


def train_autoencoder(config_path='config/config.yaml'):
    """Main training function"""
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_config = config['models']['autoencoder']
    mlflow_config = config['mlflow']
    
    # Set up MLflow
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    mlflow.set_experiment(mlflow_config['experiment_name'])
    
    # Load data
    df = load_training_data(config_path)
    
    if df is None or df.empty:
        logger.error("No training data available")
        return
    
    logger.info(f"Loaded {len(df)} training samples")
    
    # Initialize model
    detector = AnomalyDetector(
        input_dim=model_config['input_dim'],
        encoding_dim=model_config['encoding_dim'],
        hidden_dims=model_config['hidden_dims'],
        learning_rate=model_config['learning_rate']
    )
    
    # Prepare data
    features = model_config.get('features', ['demand'])
    X = detector.prepare_data(df, feature_columns=features)
    
    # Split data
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
    
    # Split test into validation and test
    X_val, X_test = train_test_split(X_test, test_size=0.5, random_state=42)
    
    # Start MLflow run
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            'input_dim': model_config['input_dim'],
            'encoding_dim': model_config['encoding_dim'],
            'hidden_dims': str(model_config['hidden_dims']),
            'learning_rate': model_config['learning_rate'],
            'batch_size': model_config['batch_size'],
            'epochs': model_config['epochs']
        })
        
        # Train model
        logger.info("Training autoencoder...")
        train_losses, val_losses = detector.train(
            X_train,
            epochs=model_config['epochs'],
            batch_size=model_config['batch_size'],
            validation_data=(X_val, None)
        )
        
        # Evaluate on test set
        test_loss = detector.evaluate(X_test)
        logger.info(f"Test reconstruction error: {test_loss:.6f}")
        
        # Predict anomalies on test set
        # For evaluation, we need ground truth labels
        # In real scenario, use labeled data or adjust threshold
        test_scores, test_predictions = detector.predict(X_test)
        
        # Log metrics
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("final_train_loss", train_losses[-1])
        mlflow.log_metric("final_val_loss", val_losses[-1] if val_losses else train_losses[-1])
        mlflow.log_metric("anomaly_threshold", detector.threshold)
        
        # Log model
        model_path = "models/autoencoder_model"
        os.makedirs(model_path, exist_ok=True)
        detector.save_model(f"{model_path}/checkpoint.pt")
        mlflow.pytorch.log_model(detector.model, "model")
        
        # Log training curves
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Train Loss')
        if val_losses:
            plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Curves')
        plt.legend()
        plt.savefig('training_curves.png')
        mlflow.log_artifact('training_curves.png')
        plt.close()
        
        logger.info("Training completed and logged to MLflow")
        
        # Save model locally
        detector.save_model('models/autoencoder_model.pt')
        logger.info("Model saved to models/autoencoder_model.pt")


if __name__ == "__main__":
    train_autoencoder()

