# ⚡ CAISO Renewable Energy Battery Optimizer

A comprehensive, end-to-end machine learning pipeline and interactive dashboard designed to optimize grid-scale battery storage operations. By ingesting live telemetry from the **California Independent System Operator (CAISO)** via the U.S. Energy Information Administration (EIA) API, this system predicts periods of extreme solar and wind over-generation.

The core objective is to calculate and forecast **Net Load** (Total Grid Demand minus Renewable Generation). By analyzing this metric, the system signals exact 24-hour targets for optimal battery charging (when renewable energy is abundant and cheap) and discharging (when demand peaks and renewables are offline).

---

## 🏗️ Architecture & Data Flow

The application relies on a modern, lightweight Python architecture designed for fast deployment, local ML inference, and real-time visualization.

```text
┌─────────────────┐       ┌─────────────────┐       ┌──────────────────────┐
│  US EIA API     │       │  Data Fetcher   │       │ Local Parquet Cache  │
│ (Live CAISO     ├──────►│ (eia_fetcher.py)├──────►│ (storage/s3_utils)   │
│  Telemetry)     │       │                 │       │                      │
└─────────────────┘       └─────────────────┘       └──────────┬───────────┘
                                                               │
                                         ┌─────────────────────┴─────────────────────┐
                                         ▼                                           ▼
                              ┌────────────────────┐                       ┌──────────────────┐
                              │ PyTorch Autoencoder│                       │   PyTorch LSTM   │
                              │ (Anomaly Detection)│                       │ (24-hr Forecast) │
                              └──────────┬─────────┘                       └─────────┬────────┘
                                         │                                           │
                                         └─────────────────────┬─────────────────────┘
                                                               ▼
                                                    ┌────────────────────┐
                                                    │ Streamlit Dashboard│
                                                    │  (dashboard/app.py)│
                                                    └────────────────────┘
```

1. **Ingestion**: The data pipeline fetches the last 72 hours of hourly CAISO demand and physical generation by fuel type (specifically `SUN` and `WND`).
2. **Feature Engineering**: The pipeline merges these streams, handles missing timestamps, and constructs the multi-dimensional tensor: `[Demand, Renewable_Generation, Net_Load]`.
3. **Inference**:
    - The **Autoencoder** evaluates the current state against a 90-day baseline to flag severe structural anomalies in the grid (e.g., massive solar dumping).
    - The **LSTM** (Long Short-Term Memory) network generates a sequential 24-hour prediction of the Net Load trajectory.
4. **Visualization**: Streamlit renders this data using glassmorphic UI components and Plotly area charts, issuing direct `CHARGE`, `DISCHARGE`, or `HOLD` commands.

---

## 🧩 Module Breakdown

### 1. Data Ingestion (`data_ingestion/eia_fetcher.py`)
Responsible for communicating with the `api.eia.gov/v2` endpoints. 
- Performs parallel requests to pull both total grid demand (`v2/electricity/rto/region-data/data/`) and generation by fuel type (`v2/electricity/rto/fuel-type-data/data/`).
- Filters generation data strictly for `SUN` (Solar) and `WND` (Wind) to dynamically calculate California's live Net Load.

### 2. Machine Learning Core (`models/`)
- **`autoencoder.py` & `train_autoencoder.py`**: A PyTorch-based neural network designed to compress and reconstruct the 3D feature array. If the reconstruction error breaches a statistical threshold (e.g., 95th percentile), the grid state is flagged as an "Extreme Curtailment Risk" (Anomaly).
- **`lstm_forecaster.py` & `train_lstm.py`**: A deep sequential network configured with a `sequence_length` of 60 hours. It looks at the past 60 hours of multi-dimensional data to predict the next 24 hours of Net Load, enabling the dashboard's battery strategy logic.

### 3. Frontend Dashboard (`dashboard/app.py`)
A reactive Streamlit web application featuring 4 distinct analytical planes:
- **CAISO Network Data**: Real-time KPI tracking and historical area-chart visualizations.
- **Extremity Radar**: A scatter-plot overlay highlighting timestamps where the Autoencoder detected severe metric dislocations.
- **Battery Strategy**: The core economic offering. Maps the LSTM's 24-hour forecast and renders colored decision-zones advising physical battery operations.
- **Analytics**: Statistical summaries of current grid infrastructure.

### 4. Storage & Config (`storage/`, `config/`)
- **`s3_utils.py`**: Handles local persistence caching (saving Pandas DataFrames as `.parquet` files) so the Streamlit dashboard doesn't spam the EIA API on every page reload.
- **`config.yaml`**: The central nervous system for hyperparameter tuning. Controls everything from the Autoencoder's hidden layers to the Streamlit layout intervals.

---

## 💡 Example Workflow: The "Duck Curve" Optimization

In California, the "Duck Curve" represents the massive influx of solar energy during the day (10:00 AM - 4:00 PM), followed by a massive spike in general demand as the sun sets (6:00 PM - 9:00 PM) when everyone goes home and turns on appliances.

**How this system handles it:**
1. **12:00 PM**: The `eia_fetcher` detects that `Renewable_Generation` is spiking and `Net_Load` is dropping into negative territory. 
2. **12:05 PM**: The LSTM accurately predicts that this Net Load valley will persist for another 4 hours before violently rocketing upwards at 6:00 PM.
3. **12:06 PM**: The Streamlit dashboard's Battery Strategy tab immediately flags a **"CHARGE"** alert. Grid operators pump this effectively-free solar energy into their battery arrays.
4. **6:30 PM**: The sun sets. Renewable generation drops to zero. Net Load spikes astronomically.
5. **6:31 PM**: The dashboard flips to a **"DISCHARGE"** alert, advising operators to dump their stored battery power back into the grid at premium pricing, stabilizing the network and avoiding fossil-fuel peaker plants.

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.8 to 3.11
- An active EIA Open Data API Key ([Register Here for Free](https://www.eia.gov/opendata/register.php))

### 1. Clone & Environment setup
```bash
git clone <your-repo-url>
cd Distributedsystems

# Create and activate a Virtual Environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### 2. Environment Variables
Create a file named `.env` in the root of the project directory and paste your API key:
```bash
EIA_API_KEY=your_actual_api_key_here
```

### 3. Initializing the ML Models
Before the dashboard can run, you must train the PyTorch models to understand the baseline geometry of the CAISO grid. The following scripts will automatically fetch 90 days of historical data and compile the network weights into the `models/` directory:

```bash
# Train the Anomaly detection radar
python models/train_autoencoder.py

# Train the 24-hour Battery Forecaster
python models/train_lstm.py
```
*Note: This process may take a few minutes depending on your CPU/GPU hardware. MLflow will automatically track the training metrics in `mlflow.db`.*

---

## 🚀 Usage

Once the models are compiled (`.pt` files in the `models/` folder), launch the interactive web dashboard:

```bash
streamlit run dashboard/app.py
```

- Navigate to `http://localhost:8501`.
- Use the sidebar configuration panel to expand the **Historical Context Window** (fetching 72 hours up to 30 days of data).
- The dashboard operates on a dynamic auto-refresh loop, allowing it to function as a live monitoring station on a secondary screen.

## 📝 License
MIT License
