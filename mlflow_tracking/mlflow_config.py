"""
MLflow Configuration and Utilities
Manages MLflow tracking for model experiments
"""

import mlflow
import mlflow.pytorch
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_mlflow(config_path='config/config.yaml'):
    """
    Set up MLflow tracking
    
    Args:
        config_path: Path to configuration file
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    mlflow_config = config['mlflow']
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    mlflow.set_experiment(mlflow_config['experiment_name'])
    
    logger.info(f"MLflow tracking URI: {mlflow_config['tracking_uri']}")
    logger.info(f"MLflow experiment: {mlflow_config['experiment_name']}")


def log_model_metrics(metrics_dict, step=None):
    """
    Log metrics to MLflow
    
    Args:
        metrics_dict: Dictionary of metric names and values
        step: Optional step number
    """
    for metric_name, metric_value in metrics_dict.items():
        if step is not None:
            mlflow.log_metric(metric_name, metric_value, step=step)
        else:
            mlflow.log_metric(metric_name, metric_value)


def log_model_params(params_dict):
    """
    Log parameters to MLflow
    
    Args:
        params_dict: Dictionary of parameter names and values
    """
    mlflow.log_params(params_dict)


def register_model(model_path, model_name, version=None):
    """
    Register model in MLflow model registry
    
    Args:
        model_path: Path to model file
        model_name: Name for the model
        version: Optional version number
    """
    try:
        mlflow.register_model(model_path, model_name)
        logger.info(f"Model registered: {model_name}")
    except Exception as e:
        logger.warning(f"Failed to register model: {e}")


if __name__ == "__main__":
    # Test MLflow setup
    setup_mlflow()
    print("MLflow setup complete")

