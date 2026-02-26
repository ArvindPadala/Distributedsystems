"""
Training Script for LSTM Time-Series Forecasting Model
Trains the model and logs to MLflow
"""

import sys
import os
import yaml
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.pytorch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.lstm_forecaster import TimeSeriesForecaster
from storage.s3_utils import PowerGridStorage
from sklearn.model_selection import train_test_split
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
        DataFrame with time-series training data
    """
    storage = PowerGridStorage(config_path=config_path)
    
    # Try to load from storage
    df = storage.load_dataframe('eia_training_data', format='parquet')
    
    if df is None and fetch_new:
        logger.info("No training data found, fetching historical EIA time-series data...")
        from data_ingestion.eia_fetcher import EIADataFetcher
        
        # Fetch 90 days of historical data
        fetcher = EIADataFetcher()
        df = fetcher.fetch_historical_data(days=90)
        
        if not df.empty:
            # Save for future use
            storage.save_dataframe(df, 'eia_training_data', format='parquet')
            logger.info(f"Fetched and saved {len(df)} historical time-series samples")
        else:
            logger.error("Failed to fetch historical data")
    
    return df


def train_lstm(config_path='config/config.yaml'):
    """Main training function"""
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_config = config['models']['lstm']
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
    forecaster = TimeSeriesForecaster(
        input_size=model_config['input_dim'],
        hidden_size=model_config['hidden_units'],
        num_layers=model_config['num_layers'],
        learning_rate=model_config['learning_rate']
    )
    
    # Prepare data
    features = model_config.get('features', ['demand'])
    target_feature = features[-1] if features else 'demand'
    
    X, y, _ = forecaster.prepare_data(
        df,
        feature_columns=features,
        target_column=target_feature,
        sequence_length=model_config['sequence_length']
    )
    
    logger.info(f"Created {len(X)} sequences of length {model_config['sequence_length']}")
    
    # Split data (time-series split)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Further split for validation
    val_split_idx = int(len(X_train) * 0.8)
    X_val = X_train[val_split_idx:]
    y_val = y_train[val_split_idx:]
    X_train = X_train[:val_split_idx]
    y_train = y_train[:val_split_idx]
    
    # Start MLflow run
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            'input_size': model_config['input_dim'],
            'hidden_size': model_config['hidden_units'],
            'num_layers': model_config['num_layers'],
            'sequence_length': model_config['sequence_length'],
            'learning_rate': model_config['learning_rate'],
            'batch_size': model_config['batch_size'],
            'epochs': model_config['epochs'],
            'forecast_horizon': model_config['forecast_horizon']
        })
        
        # Train model
        logger.info("Training LSTM model...")
        train_losses, val_losses = forecaster.train(
            X_train, y_train,
            epochs=model_config['epochs'],
            batch_size=model_config['batch_size'],
            validation_data=(X_val, y_val)
        )
        
        # Evaluate on test set
        test_predictions = forecaster.predict(X_test)
        test_loss = forecaster.evaluate(X_test, y_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, test_predictions)
        mae = mean_absolute_error(y_test, test_predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, test_predictions)
        
        logger.info(f"Test Metrics - RMSE: {rmse:.6f}, MAE: {mae:.6f}, R²: {r2:.6f}")
        
        # Log metrics
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_rmse", rmse)
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_r2", r2)
        mlflow.log_metric("final_train_loss", train_losses[-1])
        mlflow.log_metric("final_val_loss", val_losses[-1] if val_losses else train_losses[-1])
        
        # Log model
        model_path = "models/lstm_model"
        os.makedirs(model_path, exist_ok=True)
        forecaster.save_model(f"{model_path}/checkpoint.pt")
        mlflow.pytorch.log_model(forecaster.model, "model")
        
        # Log training curves
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Train Loss')
        if val_losses:
            plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('LSTM Training Curves')
        plt.legend()
        plt.savefig('lstm_training_curves.png')
        mlflow.log_artifact('lstm_training_curves.png')
        plt.close()
        
        # Log prediction plot
        plt.figure(figsize=(12, 6))
        plt.plot(y_test[:100], label='Actual', alpha=0.7)
        plt.plot(test_predictions[:100], label='Predicted', alpha=0.7)
        plt.xlabel('Time Step')
        plt.ylabel('Power Output')
        plt.title('LSTM Predictions vs Actual (First 100 samples)')
        plt.legend()
        plt.savefig('lstm_predictions.png')
        mlflow.log_artifact('lstm_predictions.png')
        plt.close()
        
        logger.info("Training completed and logged to MLflow")
        
        # Save model locally
        forecaster.save_model('models/lstm_model.pt')
        logger.info("Model saved to models/lstm_model.pt")


if __name__ == "__main__":
    train_lstm()

