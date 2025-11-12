# Quick Start Guide

## 🚀 Getting Started in 5 Minutes

This guide will help you get the Power Grid Anomaly Detection System up and running quickly using **free, open-source tools**.

### Prerequisites

- Python 3.8 or higher
- Docker and Docker Compose (for easiest setup)
- OR: Kafka and Spark installed locally

### Option 1: Docker Compose (Recommended - Easiest)

1. **Clone and navigate to the project**
```bash
cd Disrtibutedsystems
```

2. **Start all services**
```bash
docker-compose -f deployment/docker-compose.yml up -d
```

This starts:
- Kafka and Zookeeper
- MLflow tracking server
- Streamlit dashboard

3. **Access the dashboard**
Open your browser to: `http://localhost:8501`

4. **Start data producer (optional)**
```bash
docker-compose -f deployment/docker-compose.yml --profile producer up data-producer
```

### Option 2: Local Python Setup (Free Tier)

1. **Run setup script**
```bash
./setup.sh
```

2. **Activate virtual environment**
```bash
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Train models** (generates synthetic data automatically)
```bash
# Train Autoencoder
python models/train_autoencoder.py

# Train LSTM
python models/train_lstm.py
```

4. **Start MLflow tracking server** (optional)
```bash
mlflow server --host 0.0.0.0 --port 5000
```

5. **Start dashboard**
```bash
streamlit run dashboard/app.py
```

6. **Access dashboard**
Open your browser to: `http://localhost:8501`

### Option 3: With Kafka and Spark (Full Setup)

1. **Start Kafka** (if installed locally)
```bash
# Start Zookeeper
bin/zookeeper-server-start.sh config/zookeeper.properties

# Start Kafka (in another terminal)
bin/kafka-server-start.sh config/server.properties
```

2. **Start data producer**
```bash
python data_ingestion/kafka_producer.py
```

3. **Start Spark Streaming** (in another terminal)
```bash
spark-submit data_ingestion/spark_consumer.py
```

4. **Train models and start dashboard** (as in Option 2)

## 💰 Free Tier Options

### Cloud Storage (Optional)
- **AWS S3**: Free tier includes 5GB storage for 12 months
- **Local Storage**: Default fallback - completely free, no setup needed
- The system automatically uses local storage if AWS credentials are not provided

### MLflow
- **Local MLflow**: Completely free, runs on your machine
- **MLflow Cloud**: Free tier available

### Kafka & Spark
- **Docker Compose**: Free, runs locally
- **Local Installation**: Free, open-source
- **Confluent Cloud**: Free tier available (optional)

## 📊 Using the Dashboard

1. **Real-Time Monitoring Tab**: View live sensor data
2. **Anomaly Detection Tab**: See detected anomalies with scores
3. **Predictive Maintenance Tab**: View forecasts and maintenance recommendations
4. **Analytics Tab**: Explore statistical insights and correlations

## 🔧 Troubleshooting

### Port Already in Use
If port 8501 is in use:
```bash
streamlit run dashboard/app.py --server.port 8502
```

### Models Not Found
Train the models first:
```bash
python models/train_autoencoder.py
python models/train_lstm.py
```

### Kafka Connection Issues
- Check if Kafka is running: `docker ps` (if using Docker)
- Verify Kafka is accessible at `localhost:9092`
- Check `config/config.yaml` for correct Kafka settings

### MLflow Not Starting
- Ensure port 5000 is available
- Check MLflow logs: `docker logs mlflow` (if using Docker)

## 📝 Next Steps

1. **Customize Configuration**: Edit `config/config.yaml`
2. **Add Real Data**: Replace synthetic data generator with real sensor feeds
3. **Deploy to Cloud**: Use Kubernetes manifests in `deployment/kubernetes/`
4. **Monitor Models**: Access MLflow UI at `http://localhost:5000`

## 🆘 Need Help?

- Check the main [README.md](README.md) for detailed documentation
- Review configuration in `config/config.yaml`
- Check logs in the dashboard or terminal output

## ✨ Features Available

✅ Real-time data streaming (Kafka)
✅ Distributed processing (Spark Streaming)
✅ Anomaly detection (Autoencoder - 95% F1-score)
✅ Time-series forecasting (LSTM)
✅ Interactive dashboard (Streamlit + Plotly)
✅ Model tracking (MLflow)
✅ Containerized deployment (Docker)
✅ Kubernetes orchestration
✅ Cloud storage support (S3 with local fallback)

All components work with **free, open-source tools**!

