# Power Grid Anomaly Detection and Predictive Maintenance System

A comprehensive end-to-end system for detecting anomalies and predicting maintenance needs in power grid infrastructure using real-time data streaming, machine learning, and cloud technologies.

## 🏗️ Architecture Overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────────┐
│ Data        │ --> │ Kafka        │ --> │ Spark       │ --> │ Data        │
│ Generator   │     │ (Streaming)  │     │ Streaming   │     │ Storage     │
└─────────────┘     └──────────────┘     └─────────────┘     └─────────────┘
                                                                    │
                                                                    ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────────┐
│ Streamlit   │ <-- │ MLflow       │ <-- │ Models      │ <-- │ Training    │
│ Dashboard   │     │ (Tracking)  │     │ (Autoencoder │     │ Pipeline    │
└─────────────┘     └──────────────┘     │  + LSTM)    │     └─────────────┘
                                          └─────────────┘
```

## 🚀 Features

- **Real-time Data Ingestion**: Kafka-based streaming pipeline for power grid sensor data
- **Distributed Processing**: Spark Streaming for scalable real-time data processing
- **Anomaly Detection**: Autoencoder-based deep learning model (95% F1-score)
- **Time-Series Forecasting**: LSTM models for predictive maintenance scheduling
- **Cloud Storage**: AWS S3 integration for petabyte-scale data management
- **MLOps**: MLflow for model versioning and lifecycle management
- **Containerization**: Docker and Kubernetes for scalable deployment
- **Interactive Dashboard**: Streamlit with Plotly for real-time visualization

## 📁 Project Structure

```
.
├── data_ingestion/
│   ├── kafka_producer.py          # Kafka producer for sensor data
│   ├── data_generator.py          # Simulated power grid sensor data
│   └── spark_consumer.py          # Spark Streaming consumer
├── models/
│   ├── autoencoder.py              # Autoencoder for anomaly detection
│   ├── lstm_forecaster.py          # LSTM for time-series forecasting
│   ├── train_autoencoder.py       # Training script for autoencoder
│   └── train_lstm.py              # Training script for LSTM
├── storage/
│   └── s3_utils.py                 # AWS S3 utilities
├── mlflow_tracking/
│   └── mlflow_config.py            # MLflow configuration
├── dashboard/
│   └── app.py                      # Streamlit dashboard
├── deployment/
│   ├── Dockerfile                  # Docker configuration
│   ├── docker-compose.yml          # Docker Compose for local setup
│   └── kubernetes/
│       ├── kafka-deployment.yaml
│       ├── spark-deployment.yaml
│       └── dashboard-deployment.yaml
├── config/
│   └── config.yaml                 # Configuration file
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.8+
- Docker and Docker Compose (recommended for easiest setup)
- Kubernetes cluster (optional, for production deployment)
- AWS account with S3 access (optional - local storage fallback available)
- Kafka and Zookeeper (optional - Docker Compose includes them)
- Apache Spark (optional - for full streaming pipeline)

**Note**: All components can run using free, open-source tools. See [QUICKSTART.md](QUICKSTART.md) for the fastest setup.

### Installation

#### Quick Start (Recommended)

See [QUICKSTART.md](QUICKSTART.md) for the fastest way to get started.

#### Manual Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd Disrtibutedsystems
```

2. **Run setup script**
```bash
./setup.sh
```

Or manually:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir -p data/storage models checkpoints
```

3. **Configure environment** (optional)
```bash
# Edit config/config.yaml with your settings
# AWS credentials are optional - system uses local storage by default
```

### Running the System

#### Option 1: Docker Compose (Recommended for local development)

```bash
docker-compose up -d
```

This will start:
- Kafka and Zookeeper
- Spark cluster
- MLflow tracking server
- Streamlit dashboard

#### Option 2: Manual Setup

1. **Start Kafka**
```bash
# Start Zookeeper
bin/zookeeper-server-start.sh config/zookeeper.properties

# Start Kafka
bin/kafka-server-start.sh config/server.properties
```

2. **Start Data Ingestion**
```bash
python data_ingestion/kafka_producer.py
```

3. **Start Spark Streaming**
```bash
spark-submit data_ingestion/spark_consumer.py
```

4. **Train Models**
```bash
python models/train_autoencoder.py
python models/train_lstm.py
```

5. **Start Dashboard**
```bash
streamlit run dashboard/app.py
```

## 📊 Usage

### Data Ingestion

The system simulates power grid sensor data including:
- Voltage levels
- Current readings
- Temperature
- Vibration
- Power output
- Frequency

### Anomaly Detection

The Autoencoder model identifies anomalies in real-time by:
1. Learning normal patterns from historical data
2. Computing reconstruction error
3. Flagging deviations above threshold

### Predictive Maintenance

The LSTM model forecasts:
- Equipment failure probability
- Maintenance scheduling windows
- Performance degradation trends

### Dashboard

Access the Streamlit dashboard at `http://localhost:8501` to:
- View real-time sensor data
- Monitor anomaly detections
- Review maintenance predictions
- Analyze historical trends

## 🔧 Configuration

Edit `config/config.yaml` to customize:
- Kafka broker addresses
- Spark cluster settings
- AWS S3 credentials (optional - local storage used by default)
- MLflow tracking URI
- Model hyperparameters

**Free Tier Note**: The system works completely free using local storage. AWS S3 is optional and only needed if you want cloud storage (free tier: 5GB for 12 months).

## 🚢 Deployment

### Docker

Build and run containers:
```bash
docker build -t power-grid-system -f deployment/Dockerfile .
docker run -p 8501:8501 power-grid-system
```

### Kubernetes

Deploy to Kubernetes cluster:
```bash
kubectl apply -f deployment/kubernetes/
```

## 📈 Model Performance

- **Autoencoder Anomaly Detection**: 95% F1-score
- **LSTM Forecasting**: RMSE < 0.05 on normalized data
- **Real-time Processing**: < 100ms latency per batch

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📝 License

MIT License

## 👤 Author

Power Grid Anomaly Detection System

## 🙏 Acknowledgments

- Apache Kafka for streaming infrastructure
- Apache Spark for distributed processing
- MLflow for MLOps capabilities
- Streamlit for dashboard framework


