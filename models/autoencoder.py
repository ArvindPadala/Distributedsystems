"""
Autoencoder Model for Anomaly Detection
Deep learning model to detect anomalies in power grid sensor data
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Autoencoder(nn.Module):
    """Autoencoder neural network for anomaly detection"""
    
    def __init__(self, input_dim, encoding_dim=32, hidden_dims=[64, 32]):
        """
        Initialize autoencoder
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of encoding layer
            hidden_dims: List of hidden layer dimensions
        """
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
        encoder_layers.append(nn.ReLU())
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = encoding_dim
        
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        # No activation on output layer for regression
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        """Forward pass"""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        """Encode input to latent representation"""
        return self.encoder(x)
    
    def decode(self, z):
        """Decode latent representation to output"""
        return self.decoder(z)


class AnomalyDetector:
    """Anomaly detection using autoencoder"""
    
    def __init__(self, input_dim=6, encoding_dim=32, hidden_dims=[64, 32], 
                 learning_rate=0.001, device=None):
        """
        Initialize anomaly detector
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of encoding layer
            hidden_dims: List of hidden layer dimensions
            learning_rate: Learning rate for optimizer
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.model = Autoencoder(input_dim, encoding_dim, hidden_dims).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        self.scaler = StandardScaler()
        self.threshold = None
        self.input_dim = input_dim
    
    def prepare_data(self, df, feature_columns=None):
        """
        Prepare data for training/prediction
        
        Args:
            df: DataFrame with sensor data
            feature_columns: List of column names to use as features
            
        Returns:
            Normalized numpy array
        """
        if feature_columns is None:
            feature_columns = ['voltage', 'current', 'temperature', 
                             'vibration', 'power_output', 'frequency']
        
        X = df[feature_columns].values
        
        if not hasattr(self.scaler, 'mean_'):
            # Fit scaler
            X = self.scaler.fit_transform(X)
        else:
            # Transform using fitted scaler
            X = self.scaler.transform(X)
        
        return X
    
    def train(self, X_train, epochs=100, batch_size=128, validation_data=None):
        """
        Train the autoencoder
        
        Args:
            X_train: Training data (numpy array)
            epochs: Number of training epochs
            batch_size: Batch size
            validation_data: Validation data tuple (X_val, y_val) for monitoring
        """
        self.model.train()
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Shuffle data
            indices = torch.randperm(len(X_tensor))
            X_shuffled = X_tensor[indices]
            
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(X_shuffled), batch_size):
                batch = X_shuffled[i:i+batch_size]
                
                self.optimizer.zero_grad()
                reconstructed = self.model(batch)
                loss = self.criterion(reconstructed, batch)
                loss.backward()
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            train_losses.append(avg_loss)
            
            # Validation
            if validation_data is not None:
                X_val = validation_data[0]
                val_loss = self.evaluate(X_val)
                val_losses.append(val_loss)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}, Val Loss: {val_loss:.6f}")
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}")
        
        # Set threshold based on training data reconstruction errors
        self._set_threshold(X_train)
        
        return train_losses, val_losses
    
    def _set_threshold(self, X, percentile=95):
        """
        Set anomaly threshold based on reconstruction errors
        
        Args:
            X: Training data
            percentile: Percentile to use for threshold
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).cpu().numpy()
            self.threshold = np.percentile(errors, percentile)
            logger.info(f"Anomaly threshold set to: {self.threshold:.6f} (percentile {percentile})")
    
    def predict(self, X):
        """
        Predict anomalies
        
        Args:
            X: Input data (numpy array)
            
        Returns:
            Tuple of (anomaly_scores, is_anomaly)
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).cpu().numpy()
            
            is_anomaly = errors > self.threshold if self.threshold is not None else np.zeros_like(errors, dtype=bool)
            
            return errors, is_anomaly
    
    def evaluate(self, X):
        """
        Evaluate model on data
        
        Args:
            X: Input data (numpy array)
            
        Returns:
            Average reconstruction error
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed = self.model(X_tensor)
            loss = self.criterion(reconstructed, X_tensor).item()
            return loss
    
    def save_model(self, path):
        """Save model to file"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler': self.scaler,
            'threshold': self.threshold,
            'input_dim': self.input_dim
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load model from file"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler = checkpoint['scaler']
        self.threshold = checkpoint['threshold']
        self.input_dim = checkpoint['input_dim']
        logger.info(f"Model loaded from {path}")

