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
from data_ingestion.eia_fetcher import EIADataFetcher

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
        font-size: 3.2rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #00d8ff, #7367f0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        letter-spacing: -1px;
    }
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #00d8ff;
    }
    .metric-card {
        background: rgba(21, 23, 36, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border: 1px solid rgba(0, 216, 255, 0.3);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #00d8ff !important;
        border-bottom-color: #00d8ff !important;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models(config_path='config/config.yaml'):
    """Load trained models"""
    try:
        # PyTorch 2.6+ security requires adding StandardScaler to safe globals
        import torch
        from sklearn.preprocessing import StandardScaler
        from torch.serialization import add_safe_globals
        add_safe_globals([StandardScaler])
        
        # Load config to get architecture sizes
        config = load_config(config_path)
        ae_config = config['models']['autoencoder']
        lstm_config = config['models']['lstm']
        
        # Load autoencoder
        autoencoder = AnomalyDetector(
            input_dim=ae_config['input_dim'],
            encoding_dim=ae_config['encoding_dim'],
            hidden_dims=ae_config['hidden_dims']
        )
        if os.path.exists('models/autoencoder_model.pt'):
            autoencoder.load_model('models/autoencoder_model.pt')
        else:
            st.warning("Autoencoder model not found. Please train the model first.")
            autoencoder = None
        
        # Load LSTM
        lstm = TimeSeriesForecaster(
            input_size=lstm_config['input_dim'],
            hidden_size=lstm_config['hidden_units'],
            num_layers=lstm_config['num_layers']
        )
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


@st.cache_data(ttl=299)
def fetch_grid_data(hours=24):
    """Fetch real EIA data based on user time range"""
    fetcher = EIADataFetcher()
    df = fetcher.fetch_latest_data(hours=hours)
    if not df.empty:
        df['is_anomalous'] = False
        df['anomaly_type'] = None
    return df


def plot_sensor_metrics(df):
    """Plot CAISO net load tracking"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['demand'],
        mode='lines',
        name='Total Demand',
        line=dict(width=1, color='rgba(255, 255, 255, 0.4)')
    ))
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['renewable_generation'],
        mode='lines',
        name='Renewable Generation (Solar+Wind)',
        line=dict(width=2, color='#00d8ff')
    ))
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['net_load'],
        mode='lines',
        name='Net Load (Battery Target)',
        line=dict(width=3, color='#7367f0'),
        fill='tozeroy',
        fillcolor='rgba(115, 103, 240, 0.15)'
    ))
    
    fig.update_layout(
        height=450, 
        showlegend=True, 
        title_text="⚡ CAISO Live Energy Telemetry (MWh)",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E0E2E6'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Energy (MWh)"),
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_anomalies(df, anomaly_scores=None):
    """Plot detected anomalies acting as curtailment indicators"""
    fig = go.Figure()
    
    # Plot normal data
    normal_df = df[~df['is_anomalous']]
    fig.add_trace(go.Scatter(
        x=normal_df['timestamp'],
        y=normal_df['net_load'],
        mode='markers',
        name='Normal Net Load',
        marker=dict(color='rgba(0, 216, 255, 0.4)', size=6)
    ))
    
    # Plot anomalies
    anomaly_df = df[df['is_anomalous']]
    if len(anomaly_df) > 0:
        fig.add_trace(go.Scatter(
            x=anomaly_df['timestamp'],
            y=anomaly_df['net_load'],
            mode='markers',
            name='Severe Event Risk',
            marker=dict(
                size=12,
                color='#ff4b4b',
                symbol='cross',
                line=dict(color='#ff4b4b', width=2)
            ),
            hoverinfo='text',
            hovertext=[f"Risk!<br>Time: {t}<br>Net Load: {d:,.0f} MWh" for t, d in zip(anomaly_df['timestamp'], anomaly_df['net_load'])]
        ))
    
    # Add anomaly scores if available
    if anomaly_scores is not None:
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=anomaly_scores,
            mode='lines',
            name='Anomaly Score',
            yaxis='y2',
            line=dict(color='rgba(255, 170, 0, 0.6)', width=1, dash='dot')
        ))
        
        fig.update_layout(
            yaxis2=dict(
                title='Anomaly Score', 
                overlaying='y', 
                side='right',
                showgrid=False,
                tickfont=dict(color='rgba(255, 170, 0, 0.8)')
            )
        )
    
    fig.update_layout(
        title="🚨 Extreme Curtailment & System Stress Radar",
        height=450,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E0E2E6'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Net Load (MWh)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_forecast(historical_data, forecast_data, forecast_horizon=24):
    """Plot LSTM forecast for Net Load Targeting"""
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical_data['timestamp'],
        y=historical_data['net_load'],
        mode='lines',
        name='Historical Net Load',
        line=dict(color='#00d8ff', width=2),
        fill='tozeroy',
        fillcolor='rgba(0, 216, 255, 0.1)'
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
        name='Forecasted Trend',
        line=dict(color='#7367f0', width=3, dash='dash')
    ))
    
    # Optional styling to shade the forecast region
    fig.add_vrect(
        x0=last_timestamp, x1=forecast_timestamps[-1],
        fillcolor="rgba(115, 103, 240, 0.15)", opacity=0.5,
        layer="below", line_width=0,
    )
    
    fig.update_layout(
        title="🔮 Next 24-Hours Battery Priority Forecast",
        height=450,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E0E2E6'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Time"),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Forecasted Net Load (MWh)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">⚡ CAISO Renewable Energy Battery Optimizer</h1>', unsafe_allow_html=True)
    
    # Load configuration
    config = load_config()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ CAISO Configuration")
        
        # Time range dropdown maps to integer hours for the EIA Fetcher
        time_range = st.selectbox("Historical Context Window", ["Last 72 Hours", "Last Week", "Last 14 Days", "Last 30 Days"])
        
        time_map = {
            "Last 72 Hours": 72,
            "Last Week": 24 * 7,
            "Last 14 Days": 24 * 14,
            "Last 30 Days": 24 * 30
        }
        hours_to_fetch = time_map[time_range]
        
        # Refresh interval
        auto_refresh = st.checkbox("Auto Refresh", value=True)
        refresh_interval = st.slider("Refresh Interval (seconds)", 5, 60, 10)
    # Load models
    autoencoder, lstm = load_models()

    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 CAISO Network Data", "🚨 Extremity Radar", "🔋 Battery Strategy", "📈 Analytics"])
    
    # Generate or load data
    with st.spinner('Fetching live EIA telemetry...'):
        df = fetch_grid_data(hours=hours_to_fetch)
        
    if df.empty:
        st.error("No data returned from EIA API. Please check your API key and connection.")
        st.stop()
        
    # Pre-compute anomalies for the global dashboard metrics
    if autoencoder is not None:
        try:
            features = ['demand', 'renewable_generation', 'net_load']
            X = autoencoder.prepare_data(df, feature_columns=features)
            anomaly_scores, is_anomaly = autoencoder.predict(X)
            df['is_anomalous'] = is_anomaly
            df['anomaly_score'] = anomaly_scores
        except Exception:
            df['is_anomalous'] = False
            df['anomaly_score'] = 0.0
    
    # Tab 1: Real-Time Monitoring
    with tab1:
        st.header("CAISO Live Telemetry")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        current_data = df.iloc[-1]
        
        with col1:
            st.metric("Monitoring Region", current_data['sensor_id'])
        with col2:
            st.metric("Total Load", f"{current_data['demand']:,.0f} MW")
        with col3:
            st.metric("Renewable Gen.", f"{current_data['renewable_generation']:,.0f} MW")
        with col4:
            st.metric("Current Net Load", f"{current_data['net_load']:,.0f} MW", delta=f"{(current_data['renewable_generation']/current_data['demand'])*100:.1f}% Clean")
        
        # Sensor metrics plot
        st.plotly_chart(plot_sensor_metrics(df), use_container_width=True)
        
        # Data table
        with st.expander("View Raw Data"):
            st.dataframe(df.tail(100))
    
    # Tab 2: Anomaly Detection
    with tab2:
        st.header("Extreme Curtailment Risk Detection")
        
        if autoencoder is not None:
            # Detect anomalies
            try:
                features = ['demand', 'renewable_generation', 'net_load']
                X = autoencoder.prepare_data(df, feature_columns=features)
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
                    st.dataframe(anomaly_df[['timestamp', 'sensor_id', 'demand', 
                                            'anomaly_score']].sort_values('anomaly_score', ascending=False))
            except Exception as e:
                st.error(f"Error in anomaly detection: {e}")
        else:
            st.warning("Autoencoder model not loaded. Please train the model first.")
    
    # Tab 3: Predictive Maintenance
    with tab3:
        st.header("Battery Charge/Discharge Forecast")
        
        if lstm is not None:
            try:
                # Prepare data for forecasting using net load parameter
                features = ['demand', 'renewable_generation', 'net_load']
                X, y, scaled_data = lstm.prepare_data(df, feature_columns=features, target_column='net_load', sequence_length=60)
                
                if len(X) > 0:
                    # Get last sequence
                    last_sequence = scaled_data[-60:]
                    
                    # Generate forecast
                    forecast_horizon = config['models']['lstm']['forecast_horizon']
                    forecast = lstm.forecast(last_sequence, horizon=forecast_horizon)
                    
                    # Inverse transform forecast arrays back to true MWh scales
                    min_val = df['net_load'].min()
                    max_val = df['net_load'].max()
                    forecast_original = forecast * (max_val - min_val) + min_val
                    
                    # Plot forecast
                    st.plotly_chart(plot_forecast(df, forecast_original, forecast_horizon), use_container_width=True)
                    
                    # Maintenance recommendations
                    st.subheader("Automated Battery Strategy")
                    
                    # Simple logic for trading alerts
                    avg_forecast = forecast_original.mean()
                    current_avg = df['net_load'].mean()
                    min_forecast = forecast_original.min()
                    
                    if min_forecast < current_avg * 0.7:
                        st.success("💰 Deep curtailment expected. PREPARE TO CHARGE grid-scale batteries at forecasted dip.")
                    elif avg_forecast > current_avg * 1.1:
                        st.warning("⚠️ High structural Net Load predicted. PREPARE TO DISCHARGE battery power to the grid for maximum profit.")
                    else:
                        st.info("ℹ️ Stable Net Load curve. Hold battery capacities at standby.")
                    
                    # Forecast metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Current Avg Net Load", f"{current_avg:,.0f} MW")
                    with col2:
                        st.metric("Forecasted Avg Load", f"{avg_forecast:,.0f} MW")
                    with col3:
                        change = ((avg_forecast - current_avg) / current_avg) * 100
                        st.metric("24h Trend Delta", f"{change:.2f}%", delta=f"{change:.2f}%")
            except Exception as e:
                st.error(f"Error in forecasting: {e}")
        else:
            st.warning("LSTM model not loaded. Please train the model first.")
    
    # Tab 4: Analytics
    with tab4:
        st.header("Analytics & Insights")
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df[['demand', 'renewable_generation', 'net_load']].describe())
        
        # Sensor performance comparison
        st.subheader("CAISO Infrastructure Assessment")
        sensor_stats = df.groupby('sensor_id').agg({
            'net_load': 'mean',
            'is_anomalous': 'sum'
        }).reset_index()
        
        fig = px.bar(sensor_stats, x='sensor_id', y='net_load', 
                     title='Average Grid Net Load Target')
        st.plotly_chart(fig, use_container_width=True)
        
    # Auto-refresh logic (must be at the end to allow page render)
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()

