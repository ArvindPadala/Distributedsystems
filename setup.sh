#!/bin/bash

# Setup script for Power Grid Anomaly Detection System
# This script sets up the environment and installs dependencies

echo "🚀 Setting up Power Grid Anomaly Detection System..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/storage
mkdir -p models
mkdir -p checkpoints
mkdir -p logs

# Check for Kafka (optional)
if command -v kafka-topics &> /dev/null; then
    echo "✅ Kafka found"
else
    echo "⚠️  Kafka not found. Install Kafka for full functionality."
    echo "   For local testing, you can use Docker Compose instead."
fi

# Check for Spark (optional)
if command -v spark-submit &> /dev/null; then
    echo "✅ Spark found"
else
    echo "⚠️  Spark not found. Install Spark for streaming functionality."
    echo "   For local testing, you can use Docker Compose instead."
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Configure config/config.yaml with your settings"
echo "2. Train models: python models/train_autoencoder.py && python models/train_lstm.py"
echo "3. Start dashboard: streamlit run dashboard/app.py"
echo "4. Or use Docker Compose: docker-compose up"

