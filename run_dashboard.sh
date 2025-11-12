#!/bin/bash

# Quick script to run the dashboard

echo "🚀 Starting Power Grid Monitoring Dashboard..."

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check if models exist
if [ ! -f "models/autoencoder_model.pt" ] || [ ! -f "models/lstm_model.pt" ]; then
    echo "⚠️  Models not found. Training models first..."
    
    if [ ! -f "models/autoencoder_model.pt" ]; then
        echo "Training Autoencoder..."
        python models/train_autoencoder.py
    fi
    
    if [ ! -f "models/lstm_model.pt" ]; then
        echo "Training LSTM..."
        python models/train_lstm.py
    fi
fi

# Start MLflow if not running
if ! pgrep -f "mlflow server" > /dev/null; then
    echo "Starting MLflow server..."
    mlflow server --host 0.0.0.0 --port 5000 &
    sleep 2
fi

# Start dashboard
echo "Starting Streamlit dashboard..."
streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0

