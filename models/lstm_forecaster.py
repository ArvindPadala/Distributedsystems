"""
LSTM Model for Time-Series Forecasting
Predictive maintenance forecasting using LSTM neural networks
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMForecaster(nn.Module):
    """LSTM model for time-series forecasting"""
    
    def __init__(self, input_size=6, hidden_size=50, num_layers=2, output_size=1):
        """
        Initialize LSTM forecaster
        
        Args:
            input_size: Number of input features
            hidden_size: Number of LSTM hidden units
            num_layers: Number of LSTM layers
            output_size: Number of output features to predict
        """
        super(LSTMForecaster, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, sequence_length, features)
            
        Returns:
            Output tensor of shape (batch, output_size)
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the last output
        last_output = lstm_out[:, -1, :]
        
        # Fully connected layer
        output = self.fc(last_output)
        
        return output


class TimeSeriesForecaster:
    """Time-series forecasting using LSTM"""
    
    def __init__(self, input_size=6, hidden_size=50, num_layers=2,
                 learning_rate=0.001, device=None):
        """
        Initialize time-series forecaster
        
        Args:
            input_size: Number of input features
            hidden_size: Number of LSTM hidden units
            num_layers: Number of LSTM layers
            learning_rate: Learning rate for optimizer
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.model = LSTMForecaster(input_size, hidden_size, num_layers).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        self.scaler = MinMaxScaler()
        self.input_size = input_size
        self.sequence_length = 60  # Default sequence length
    
    def create_sequences(self, data, sequence_length, target_col=None):
        """
        Create sequences for LSTM training
        
        Args:
            data: Input data (numpy array)
            sequence_length: Length of input sequences
            target_col: Column index to predict (None for all features)
            
        Returns:
            Tuple of (X, y) sequences
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:i+sequence_length])
            if target_col is not None:
                y.append(data[i+sequence_length, target_col])
            else:
                y.append(data[i+sequence_length])
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, df, feature_columns=None, target_column='power_output', 
                     sequence_length=60):
        """
        Prepare data for training/prediction
        
        Args:
            df: DataFrame with time-series data
            feature_columns: List of column names to use as features
            target_column: Column name to predict
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X, y, scaler_fitted_data)
        """
        if feature_columns is None:
            feature_columns = ['voltage', 'current', 'temperature', 
                             'vibration', 'power_output', 'frequency']
        
        # Sort by timestamp if available
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp')
        
        data = df[feature_columns].values
        
        # Scale data
        if not hasattr(self.scaler, 'data_min_'):
            data_scaled = self.scaler.fit_transform(data)
        else:
            data_scaled = self.scaler.transform(data)
        
        self.sequence_length = sequence_length
        
        # Create sequences
        X, y = self.create_sequences(data_scaled, sequence_length, 
                                     target_col=feature_columns.index(target_column) if target_column in feature_columns else None)
        
        return X, y, data_scaled
    
    def train(self, X_train, y_train, epochs=50, batch_size=32, validation_data=None):
        """
        Train the LSTM model
        
        Args:
            X_train: Training sequences (numpy array)
            y_train: Training targets (numpy array)
            epochs: Number of training epochs
            batch_size: Batch size
            validation_data: Validation data tuple (X_val, y_val) for monitoring
        """
        self.model.train()
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)
        
        # Reshape y if needed
        if len(y_tensor.shape) == 1:
            y_tensor = y_tensor.unsqueeze(1)
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Shuffle data
            indices = torch.randperm(len(X_tensor))
            X_shuffled = X_tensor[indices]
            y_shuffled = y_tensor[indices]
            
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(X_shuffled), batch_size):
                batch_X = X_shuffled[i:i+batch_size]
                batch_y = y_shuffled[i:i+batch_size]
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_X)
                loss = self.criterion(predictions, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            train_losses.append(avg_loss)
            
            # Validation
            if validation_data is not None:
                X_val, y_val = validation_data
                val_loss = self.evaluate(X_val, y_val)
                val_losses.append(val_loss)
                
                if (epoch + 1) % 5 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}, Val Loss: {val_loss:.6f}")
            else:
                if (epoch + 1) % 5 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}")
        
        return train_losses, val_losses
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Input sequences (numpy array)
            
        Returns:
            Predictions (numpy array)
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor).cpu().numpy()
            return predictions
    
    def forecast(self, last_sequence, horizon=24):
        """
        Forecast future values
        
        Args:
            last_sequence: Last known sequence (numpy array of shape (sequence_length, features))
            horizon: Number of steps to forecast ahead
            
        Returns:
            Forecasted values (numpy array)
        """
        self.model.eval()
        forecasts = []
        current_sequence = last_sequence.copy()
        
        with torch.no_grad():
            for _ in range(horizon):
                # Prepare input
                X_input = torch.FloatTensor(current_sequence.reshape(1, self.sequence_length, -1)).to(self.device)
                
                # Predict next value
                prediction = self.model(X_input).cpu().numpy()[0]
                forecasts.append(prediction[0])
                
                # Update sequence (rolling window)
                current_sequence = np.roll(current_sequence, -1, axis=0)
                # Use prediction as next input (assuming single feature prediction)
                if len(prediction) == 1:
                    current_sequence[-1, -1] = prediction[0]  # Update last feature
                else:
                    current_sequence[-1] = prediction
        
        return np.array(forecasts)
    
    def evaluate(self, X, y):
        """
        Evaluate model on data
        
        Args:
            X: Input sequences (numpy array)
            y: Target values (numpy array)
            
        Returns:
            Average loss
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_tensor = torch.FloatTensor(y).to(self.device)
            
            if len(y_tensor.shape) == 1:
                y_tensor = y_tensor.unsqueeze(1)
            
            predictions = self.model(X_tensor)
            loss = self.criterion(predictions, y_tensor).item()
            return loss
    
    def save_model(self, path):
        """Save model to file"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler': self.scaler,
            'input_size': self.input_size,
            'sequence_length': self.sequence_length
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load model from file"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler = checkpoint['scaler']
        self.input_size = checkpoint['input_size']
        self.sequence_length = checkpoint['sequence_length']
        logger.info(f"Model loaded from {path}")

