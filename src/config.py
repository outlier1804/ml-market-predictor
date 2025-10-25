"""
Configuration module for ML Market Predictor.

This module contains all configuration settings for the machine learning
pipeline including data sources, model parameters, and evaluation metrics.
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import yaml

@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    
    # Data sources
    tickers: List[str] = None
    start_date: str = "2020-01-01"
    end_date: str = "2023-12-31"
    data_source: str = "yfinance"
    
    # Data preprocessing
    target_column: str = "Close"
    prediction_horizon: int = 1  # days ahead to predict
    lookback_window: int = 60  # days of historical data for features
    
    # Feature engineering
    technical_indicators: List[str] = None
    lag_features: List[int] = None
    rolling_windows: List[int] = None
    
    def __post_init__(self):
        if self.tickers is None:
            self.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
        
        if self.technical_indicators is None:
            self.technical_indicators = [
                "sma", "ema", "rsi", "macd", "bollinger_bands", 
                "atr", "stochastic", "williams_r", "cci", "roc"
            ]
        
        if self.lag_features is None:
            self.lag_features = [1, 2, 3, 5, 10, 20]
        
        if self.rolling_windows is None:
            self.rolling_windows = [5, 10, 20, 50]

@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    
    # Model types to train
    models: List[str] = None
    
    # Random Forest parameters
    rf_n_estimators: int = 100
    rf_max_depth: int = 10
    rf_min_samples_split: int = 5
    rf_min_samples_leaf: int = 2
    rf_random_state: int = 42
    
    # XGBoost parameters
    xgb_n_estimators: int = 100
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_random_state: int = 42
    
    # LSTM parameters
    lstm_sequence_length: int = 60
    lstm_units: int = 50
    lstm_dropout: float = 0.2
    lstm_recurrent_dropout: float = 0.2
    lstm_epochs: int = 100
    lstm_batch_size: int = 32
    lstm_validation_split: float = 0.2
    
    # Training parameters
    test_size: float = 0.2
    validation_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    
    def __post_init__(self):
        if self.models is None:
            self.models = ["random_forest", "xgboost", "lstm"]

@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    
    # Metrics to calculate
    regression_metrics: List[str] = None
    classification_metrics: List[str] = None
    
    # Cross-validation
    cv_folds: int = 5
    cv_scoring: str = "neg_mean_squared_error"
    
    # Feature importance
    calculate_feature_importance: bool = True
    top_n_features: int = 20
    
    # Explainability
    use_shap: bool = True
    use_lime: bool = True
    shap_sample_size: int = 100
    
    def __post_init__(self):
        if self.regression_metrics is None:
            self.regression_metrics = [
                "mse", "rmse", "mae", "mape", "r2", "adjusted_r2"
            ]
        
        if self.classification_metrics is None:
            self.classification_metrics = [
                "accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr"
            ]

@dataclass
class DashboardConfig:
    """Configuration for Streamlit dashboard."""
    
    # Dashboard settings
    page_title: str = "ML Market Predictor"
    page_icon: str = "📈"
    layout: str = "wide"
    
    # Model comparison
    compare_models: bool = True
    show_feature_importance: bool = True
    show_predictions: bool = True
    show_explainability: bool = True
    
    # Visualization
    chart_height: int = 400
    chart_theme: str = "plotly_white"
    color_palette: List[str] = None
    
    def __post_init__(self):
        if self.color_palette is None:
            self.color_palette = [
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", 
                "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
            ]

class Config:
    """Main configuration class that combines all config sections."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML configuration file (optional)
        """
        self.data = DataConfig()
        self.model = ModelConfig()
        self.evaluation = EvaluationConfig()
        self.dashboard = DashboardConfig()
        
        if config_path and os.path.exists(config_path):
            self.load_from_yaml(config_path)
    
    def load_from_yaml(self, config_path: str):
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            config_dict = yaml.safe_load(file)
        
        # Update data config
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
        
        # Update model config
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        # Update evaluation config
        if 'evaluation' in config_dict:
            for key, value in config_dict['evaluation'].items():
                if hasattr(self.evaluation, key):
                    setattr(self.evaluation, key, value)
        
        # Update dashboard config
        if 'dashboard' in config_dict:
            for key, value in config_dict['dashboard'].items():
                if hasattr(self.dashboard, key):
                    setattr(self.dashboard, key, value)
    
    def save_to_yaml(self, config_path: str):
        """Save configuration to YAML file."""
        config_dict = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'evaluation': self.evaluation.__dict__,
            'dashboard': self.dashboard.__dict__
        }
        
        with open(config_path, 'w') as file:
            yaml.dump(config_dict, file, default_flow_style=False, indent=2)
    
    def get_model_params(self, model_name: str) -> Dict[str, Any]:
        """Get parameters for a specific model."""
        if model_name == "random_forest":
            return {
                'n_estimators': self.model.rf_n_estimators,
                'max_depth': self.model.rf_max_depth,
                'min_samples_split': self.model.rf_min_samples_split,
                'min_samples_leaf': self.model.rf_min_samples_leaf,
                'random_state': self.model.rf_random_state
            }
        elif model_name == "xgboost":
            return {
                'n_estimators': self.model.xgb_n_estimators,
                'max_depth': self.model.xgb_max_depth,
                'learning_rate': self.model.xgb_learning_rate,
                'subsample': self.model.xgb_subsample,
                'colsample_bytree': self.model.xgb_colsample_bytree,
                'random_state': self.model.xgb_random_state
            }
        elif model_name == "lstm":
            return {
                'sequence_length': self.model.lstm_sequence_length,
                'units': self.model.lstm_units,
                'dropout': self.model.lstm_dropout,
                'recurrent_dropout': self.model.lstm_recurrent_dropout,
                'epochs': self.model.lstm_epochs,
                'batch_size': self.model.lstm_batch_size,
                'validation_split': self.model.lstm_validation_split
            }
        else:
            raise ValueError(f"Unknown model: {model_name}")

# Global configuration instance
config = Config()

# Convenience functions
def get_config() -> Config:
    """Get the global configuration instance."""
    return config

def update_config(**kwargs):
    """Update configuration parameters."""
    for section, params in kwargs.items():
        if hasattr(config, section):
            section_obj = getattr(config, section)
            for key, value in params.items():
                if hasattr(section_obj, key):
                    setattr(section_obj, key, value)
                else:
                    print(f"Warning: Unknown parameter {key} in section {section}")

if __name__ == "__main__":
    # Example usage
    config = Config()
    print("Data Config:")
    print(f"  Tickers: {config.data.tickers}")
    print(f"  Start Date: {config.data.start_date}")
    print(f"  End Date: {config.data.end_date}")
    
    print("\nModel Config:")
    print(f"  Models: {config.model.models}")
    print(f"  Test Size: {config.model.test_size}")
    
    print("\nEvaluation Config:")
    print(f"  CV Folds: {config.evaluation.cv_folds}")
    print(f"  Use SHAP: {config.evaluation.use_shap}")
