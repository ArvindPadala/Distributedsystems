"""
Streamlit Dashboard for Power Grid Anomaly Detection and Predictive Maintenance
Interactive visualization of real-time data, anomalies, and forecasts
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
import os
from datetime import datetime, timedelta
import time

# Import models
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.autoencoder import AnomalyDetector
from models.lstm_forecaster import TimeSeriesForecaster
from storage.s3_utils import PowerGridStorage
from data_ingestion.data_generator import PowerGridDataGenerator

# Page configuration
st.set_page_config(
    page_title="Power Grid Monitoring Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models(config_path='config/config.yaml'):
    """Load trained models"""
    try:
        # Load autoencoder
        autoencoder = AnomalyDetector()
        if os.path.exists('models/autoencoder_model.pt'):
            autoencoder.load_model('models/autoencoder_model.pt')
        else:
            st.warning("Autoencoder model not found. Please train the model first.")
            autoencoder = None
        
        # Load LSTM
        lstm = TimeSeriesForecaster()
        if os.path.exists('models/lstm_model.pt'):
            lstm.load_model('models/lstm_model.pt')
        else:
            st.warning("LSTM model not found. Please train the model first.")
            lstm = None
        
        return autoencoder, lstm
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None


@st.cache_data
def load_config(config_path='config/config.yaml'):
    """Load configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def generate_sample_data(num_points=100):
    """Generate sample data for demonstration"""
    generator = PowerGridDataGenerator(num_sensors=10, anomaly_probability=0.1)
    batch = generator.generate_batch(num_points=num_points)
    df = generator.to_dataframe(batch)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def plot_sensor_metrics(df):
    """Plot sensor metrics over time"""
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=('Voltage', 'Current', 'Temperature', 'Vibration', 'Power Output', 'Frequency'),
        vertical_spacing=0.1
    )
    
    metrics = [
        ('voltage', 1, 1), ('current', 1, 2),
        ('temperature', 2, 1), ('vibration', 2, 2),
        ('power_output', 3, 1), ('frequency', 3, 2)
    ]
    
    for metric, row, col in metrics:
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df[metric],
                mode='lines',
                name=metric.replace('_', ' ').title(),
                line=dict(width=2)
            ),
            row=row, col=col
        )
    
    fig.update_layout(height=800, showlegend=False, title_text="Sensor Metrics Over Time")
    return fig


def plot_anomalies(df, anomaly_scores=None):
    """Plot detected anomalies"""
    fig = go.Figure()
    
    # Plot normal data
    normal_df = df[~df['is_anomalous']]
    fig.add_trace(go.Scatter(
        x=normal_df['timestamp'],
        y=normal_df['power_output'],
        mode='markers',
        name='Normal',
        marker=dict(color='blue', size=5)
    ))
    
    # Plot anomalies
    anomaly_df = df[df['is_anomalous']]
    if len(anomaly_df) > 0:
        fig.add_trace(go.Scatter(
            x=anomaly_df['timestamp'],
            y=anomaly_df['power_output'],
            mode='markers',
            name='Anomaly',
            marker=dict(color='red', size=10, symbol='x')
        ))
    
    # Add anomaly scores if available
    if anomaly_scores is not None:
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=anomaly_scores,
            mode='lines',
            name='Anomaly Score',
            yaxis='y2',
            line=dict(color='orange', dash='dash')
        ))
        fig.update_layout(yaxis2=dict(title='Anomaly Score', overlaying='y', side='right'))
    
    fig.update_layout(
        title="Anomaly Detection Results",
        xaxis_title="Time",
        yaxis_title="Power Output",
        height=400
    )
    return fig


def plot_forecast(historical_data, forecast_data, forecast_horizon=24):
    """Plot LSTM forecast"""
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical_data['timestamp'],
        y=historical_data['power_output'],
        mode='lines',
        name='Historical',
        line=dict(color='blue', width=2)
    ))
    
    # Forecast
    last_timestamp = historical_data['timestamp'].iloc[-1]
    forecast_timestamps = pd.date_range(
        start=last_timestamp + timedelta(hours=1),
        periods=forecast_horizon,
        freq='H'
    )
    
    fig.add_trace(go.Scatter(
        x=forecast_timestamps,
        y=forecast_data,
        mode='lines',
        name='Forecast',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title="Power Output Forecast (LSTM)",
        xaxis_title="Time",
        yaxis_title="Power Output (MW)",
        height=400
    )
    return fig


def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">⚡ Power Grid Monitoring Dashboard</h1>', unsafe_allow_html=True)
    
    # Load configuration
    config = load_config()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data source selection
        data_source = st.radio(
            "Data Source",
            ["Live Stream", "Historical Data", "Synthetic Data"]
        )
        
        # Number of sensors
        num_sensors = st.slider("Number of Sensors", 1, 20, 10)
        
        # Time range
        time_range = st.selectbox("Time Range", ["Last Hour", "Last 6 Hours", "Last 24 Hours", "Last Week"])
        
        # Refresh interval
        auto_refresh = st.checkbox("Auto Refresh", value=True)
        refresh_interval = st.slider("Refresh Interval (seconds)", 5, 60, 10)
        
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()
    
    # Load models
    autoencoder, lstm = load_models()
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Real-Time Monitoring", "🚨 Anomaly Detection", "🔮 Predictive Maintenance", "📈 Analytics"])
    
    # Generate or load data
    if data_source == "Synthetic Data":
        df = generate_sample_data(num_points=100)
    else:
        # In production, load from storage or stream
        df = generate_sample_data(num_points=100)
    
    # Tab 1: Real-Time Monitoring
    with tab1:
        st.header("Real-Time Sensor Data")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Active Sensors", num_sensors)
        with col2:
            st.metric("Avg Power Output", f"{df['power_output'].mean():.2f} MW")
        with col3:
            st.metric("Avg Temperature", f"{df['temperature'].mean():.1f} °C")
        with col4:
            anomaly_count = df['is_anomalous'].sum()
            st.metric("Anomalies Detected", anomaly_count, delta=f"{anomaly_count/len(df)*100:.1f}%")
        
        # Sensor metrics plot
        st.plotly_chart(plot_sensor_metrics(df), use_container_width=True)
        
        # Data table
        with st.expander("View Raw Data"):
            st.dataframe(df[['timestamp', 'sensor_id', 'voltage', 'current', 'temperature', 
                            'power_output', 'is_anomalous']].head(100))
    
    # Tab 2: Anomaly Detection
    with tab2:
        st.header("Anomaly Detection Results")
        
        if autoencoder is not None:
            # Detect anomalies
            try:
                X = autoencoder.prepare_data(df)
                anomaly_scores, is_anomaly = autoencoder.predict(X)
                
                # Add predictions to dataframe
                df['predicted_anomaly'] = is_anomaly
                df['anomaly_score'] = anomaly_scores
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Anomalies", int(is_anomaly.sum()))
                with col2:
                    st.metric("Anomaly Rate", f"{is_anomaly.mean()*100:.2f}%")
                with col3:
                    st.metric("Avg Anomaly Score", f"{anomaly_scores.mean():.4f}")
                
                # Anomaly plot
                st.plotly_chart(plot_anomalies(df, anomaly_scores), use_container_width=True)
                
                # Anomaly details
                anomaly_df = df[is_anomaly]
                if len(anomaly_df) > 0:
                    st.subheader("Anomaly Details")
                    st.dataframe(anomaly_df[['timestamp', 'sensor_id', 'voltage', 'current', 
                                            'temperature', 'anomaly_score']].sort_values('anomaly_score', ascending=False))
            except Exception as e:
                st.error(f"Error in anomaly detection: {e}")
        else:
            st.warning("Autoencoder model not loaded. Please train the model first.")
    
    # Tab 3: Predictive Maintenance
    with tab3:
        st.header("Predictive Maintenance Forecast")
        
        if lstm is not None:
            try:
                # Prepare data for forecasting
                X, y, scaled_data = lstm.prepare_data(df, sequence_length=60, target_column='power_output')
                
                if len(X) > 0:
                    # Get last sequence
                    last_sequence = scaled_data[-60:]
                    
                    # Generate forecast
                    forecast_horizon = config['models']['lstm']['forecast_horizon']
                    forecast = lstm.forecast(last_sequence, horizon=forecast_horizon)
                    
                    # Inverse transform forecast
                    # Note: This is simplified - in production, properly inverse transform
                    forecast_original = forecast * (df['power_output'].max() - df['power_output'].min()) + df['power_output'].min()
                    
                    # Plot forecast
                    st.plotly_chart(plot_forecast(df, forecast_original, forecast_horizon), use_container_width=True)
                    
                    # Maintenance recommendations
                    st.subheader("Maintenance Recommendations")
                    
                    # Simple logic for maintenance alerts
                    avg_forecast = forecast_original.mean()
                    current_avg = df['power_output'].mean()
                    
                    if avg_forecast < current_avg * 0.9:
                        st.warning("⚠️ Performance degradation detected. Schedule maintenance within 48 hours.")
                    elif avg_forecast < current_avg * 0.95:
                        st.info("ℹ️ Minor performance decline. Schedule maintenance within 1 week.")
                    else:
                        st.success("✅ System operating normally. No immediate maintenance required.")
                    
                    # Forecast metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Current Avg Power", f"{current_avg:.2f} MW")
                    with col2:
                        st.metric("Forecasted Avg Power", f"{avg_forecast:.2f} MW")
                    with col3:
                        change = ((avg_forecast - current_avg) / current_avg) * 100
                        st.metric("Expected Change", f"{change:.2f}%", delta=f"{change:.2f}%")
            except Exception as e:
                st.error(f"Error in forecasting: {e}")
        else:
            st.warning("LSTM model not loaded. Please train the model first.")
    
    # Tab 4: Analytics
    with tab4:
        st.header("Analytics & Insights")
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df[['voltage', 'current', 'temperature', 'vibration', 'power_output', 'frequency']].describe())
        
        # Correlation matrix
        st.subheader("Feature Correlations")
        corr_matrix = df[['voltage', 'current', 'temperature', 'vibration', 'power_output', 'frequency']].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale="RdBu")
        st.plotly_chart(fig, use_container_width=True)
        
        # Sensor performance comparison
        st.subheader("Sensor Performance Comparison")
        sensor_stats = df.groupby('sensor_id').agg({
            'power_output': 'mean',
            'temperature': 'mean',
            'is_anomalous': 'sum'
        }).reset_index()
        
        fig = px.bar(sensor_stats, x='sensor_id', y='power_output', 
                     title='Average Power Output by Sensor')
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()

