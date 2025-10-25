"""
Machine learning training module for ML Market Predictor.

This module provides comprehensive ML model training capabilities including
Random Forest, XGBoost, and LSTM models for financial market prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import joblib
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Traditional ML models
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, classification_report
)

# XGBoost
import xgboost as xgb

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# SHAP for explainability
import shap

from .config import get_config

logger = logging.getLogger(__name__)

class MLTrainer:
    """
    Comprehensive machine learning trainer for financial market prediction.
    """
    
    def __init__(self, config=None):
        """
        Initialize ML trainer.
        
        Args:
            config: Configuration object (optional)
        """
        self.config = config or get_config()
        self.models = {}
        self.model_metrics = {}
        self.feature_importance = {}
        self.explainers = {}
        
    def train_all_models(self, 
                        X_train: pd.DataFrame, 
                        y_train: pd.Series,
                        X_test: pd.DataFrame, 
                        y_test: pd.Series,
                        problem_type: str = "classification") -> Dict[str, Any]:
        """
        Train all configured models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            problem_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with trained models and metrics
        """
        results = {}
        
        for model_name in self.config.model.models:
            try:
                logger.info(f"Training {model_name}...")
                
                if model_name == "random_forest":
                    model, metrics = self._train_random_forest(X_train, y_train, X_test, y_test, problem_type)
                elif model_name == "xgboost":
                    model, metrics = self._train_xgboost(X_train, y_train, X_test, y_test, problem_type)
                elif model_name == "lstm":
                    model, metrics = self._train_lstm(X_train, y_train, X_test, y_test, problem_type)
                else:
                    logger.warning(f"Unknown model: {model_name}")
                    continue
                
                self.models[model_name] = model
                self.model_metrics[model_name] = metrics
                results[model_name] = {
                    'model': model,
                    'metrics': metrics
                }
                
                logger.info(f"{model_name} training completed. Metrics: {metrics}")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                continue
        
        return results
    
    def _train_random_forest(self, 
                            X_train: pd.DataFrame, 
                            y_train: pd.Series,
                            X_test: pd.DataFrame, 
                            y_test: pd.Series,
                            problem_type: str) -> Tuple[Any, Dict]:
        """Train Random Forest model."""
        params = self.config.get_model_params("random_forest")
        
        if problem_type == "classification":
            model = RandomForestClassifier(**params)
        else:
            model = RandomForestRegressor(**params)
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if problem_type == "classification" else None
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba, problem_type)
        
        # Feature importance
        self.feature_importance["random_forest"] = dict(zip(X_train.columns, model.feature_importances_))
        
        return model, metrics
    
    def _train_xgboost(self, 
                      X_train: pd.DataFrame, 
                      y_train: pd.Series,
                      X_test: pd.DataFrame, 
                      y_test: pd.Series,
                      problem_type: str) -> Tuple[Any, Dict]:
        """Train XGBoost model."""
        params = self.config.get_model_params("xgboost")
        
        if problem_type == "classification":
            model = xgb.XGBClassifier(**params)
        else:
            model = xgb.XGBRegressor(**params)
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if problem_type == "classification" else None
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba, problem_type)
        
        # Feature importance
        self.feature_importance["xgboost"] = dict(zip(X_train.columns, model.feature_importances_))
        
        return model, metrics
    
    def _train_lstm(self, 
                   X_train: pd.DataFrame, 
                   y_train: pd.Series,
                   X_test: pd.DataFrame, 
                   y_test: pd.Series,
                   problem_type: str) -> Tuple[Any, Dict]:
        """Train LSTM model."""
        params = self.config.get_model_params("lstm")
        
        # Reshape data for LSTM (samples, timesteps, features)
        sequence_length = params['sequence_length']
        
        X_train_lstm = self._reshape_for_lstm(X_train, sequence_length)
        X_test_lstm = self._reshape_for_lstm(X_test, sequence_length)
        
        # Adjust target data
        y_train_lstm = y_train.iloc[sequence_length-1:]
        y_test_lstm = y_test.iloc[sequence_length-1:]
        
        # Build LSTM model
        model = self._build_lstm_model(X_train_lstm.shape[1:], params, problem_type)
        
        # Prepare target for classification
        if problem_type == "classification":
            y_train_lstm = to_categorical(y_train_lstm)
            y_test_lstm = to_categorical(y_test_lstm)
        
        # Train model
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        history = model.fit(
            X_train_lstm, y_train_lstm,
            epochs=params['epochs'],
            batch_size=params['batch_size'],
            validation_split=params['validation_split'],
            callbacks=callbacks,
            verbose=0
        )
        
        # Make predictions
        y_pred = model.predict(X_test_lstm)
        
        if problem_type == "classification":
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_pred_proba = y_pred
            y_test_classes = np.argmax(y_test_lstm, axis=1)
        else:
            y_pred_classes = y_pred.flatten()
            y_pred_proba = None
            y_test_classes = y_test_lstm
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test_classes, y_pred_classes, y_pred_proba, problem_type)
        
        return model, metrics
    
    def _build_lstm_model(self, input_shape: Tuple, params: Dict, problem_type: str) -> tf.keras.Model:
        """Build LSTM model architecture."""
        model = Sequential()
        
        # LSTM layers
        model.add(LSTM(
            units=params['units'],
            return_sequences=True,
            input_shape=input_shape,
            dropout=params['dropout'],
            recurrent_dropout=params['recurrent_dropout']
        ))
        
        model.add(LSTM(
            units=params['units'] // 2,
            return_sequences=False,
            dropout=params['dropout'],
            recurrent_dropout=params['recurrent_dropout']
        ))
        
        # Dense layers
        model.add(Dense(64, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        
        model.add(Dense(32, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        
        # Output layer
        if problem_type == "classification":
            model.add(Dense(2, activation='softmax'))  # Binary classification
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            model.add(Dense(1, activation='linear'))
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='mse',
                metrics=['mae']
            )
        
        return model
    
    def _reshape_for_lstm(self, X: pd.DataFrame, sequence_length: int) -> np.ndarray:
        """Reshape data for LSTM input."""
        X_array = X.values
        X_lstm = []
        
        for i in range(sequence_length, len(X_array)):
            X_lstm.append(X_array[i-sequence_length:i])
        
        return np.array(X_lstm)
    
    def _calculate_metrics(self, 
                          y_true: np.ndarray, 
                          y_pred: np.ndarray, 
                          y_pred_proba: Optional[np.ndarray],
                          problem_type: str) -> Dict:
        """Calculate comprehensive metrics."""
        metrics = {}
        
        if problem_type == "classification":
            # Classification metrics
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted')
            
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            
        else:
            # Regression metrics
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['r2'] = r2_score(y_true, y_pred)
            
            # Additional regression metrics
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            metrics['mape'] = mape
        
        return metrics
    
    def cross_validate_model(self, 
                           model: Any, 
                           X: pd.DataFrame, 
                           y: pd.Series,
                           cv_folds: int = 5,
                           problem_type: str = "classification") -> Dict:
        """Perform cross-validation on a model."""
        if problem_type == "classification":
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        else:
            scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        cv_scores = {}
        
        for score in scoring:
            scores = cross_val_score(model, X, y, cv=cv_folds, scoring=score)
            cv_scores[score] = {
                'mean': scores.mean(),
                'std': scores.std(),
                'scores': scores.tolist()
            }
        
        return cv_scores
    
    def hyperparameter_tuning(self, 
                            model_name: str,
                            X_train: pd.DataFrame, 
                            y_train: pd.Series,
                            problem_type: str = "classification") -> Dict:
        """Perform hyperparameter tuning for a model."""
        if model_name == "random_forest":
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            if problem_type == "classification":
                base_model = RandomForestClassifier()
            else:
                base_model = RandomForestRegressor()
                
        elif model_name == "xgboost":
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            }
            
            if problem_type == "classification":
                base_model = xgb.XGBClassifier()
            else:
                base_model = xgb.XGBRegressor()
        else:
            logger.warning(f"Hyperparameter tuning not implemented for {model_name}")
            return {}
        
        # Use TimeSeriesSplit for financial data
        tscv = TimeSeriesSplit(n_splits=3)
        
        # Grid search
        grid_search = GridSearchCV(
            base_model, 
            param_grid, 
            cv=tscv, 
            scoring='neg_mean_squared_error' if problem_type == "regression" else 'accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_model': grid_search.best_estimator_
        }
    
    def create_explainability(self, 
                            model: Any, 
                            X_test: pd.DataFrame, 
                            model_name: str) -> Dict:
        """Create model explainability using SHAP."""
        if model_name == "lstm":
            logger.warning("SHAP explainability not implemented for LSTM models")
            return {}
        
        try:
            # Create SHAP explainer
            if hasattr(model, 'predict_proba'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
            else:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
            
            self.explainers[model_name] = explainer
            
            # Calculate feature importance from SHAP values
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification, use positive class
            
            feature_importance = np.abs(shap_values).mean(axis=0)
            self.feature_importance[f"{model_name}_shap"] = dict(zip(X_test.columns, feature_importance))
            
            return {
                'explainer': explainer,
                'shap_values': shap_values,
                'feature_importance': dict(zip(X_test.columns, feature_importance))
            }
            
        except Exception as e:
            logger.error(f"Error creating explainability for {model_name}: {e}")
            return {}
    
    def save_models(self, save_dir: str = "models"):
        """Save trained models to disk."""
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        for model_name, model in self.models.items():
            if model_name == "lstm":
                # Save Keras model
                model.save(save_path / f"{model_name}_model.h5")
            else:
                # Save sklearn/xgboost model
                joblib.dump(model, save_path / f"{model_name}_model.pkl")
        
        # Save metrics
        with open(save_path / "model_metrics.pkl", 'wb') as f:
            pickle.dump(self.model_metrics, f)
        
        # Save feature importance
        with open(save_path / "feature_importance.pkl", 'wb') as f:
            pickle.dump(self.feature_importance, f)
        
        logger.info(f"Models saved to {save_path}")
    
    def load_models(self, load_dir: str = "models"):
        """Load trained models from disk."""
        load_path = Path(load_dir)
        
        if not load_path.exists():
            logger.warning(f"Model directory {load_path} does not exist")
            return
        
        # Load models
        for model_name in self.config.model.models:
            if model_name == "lstm":
                model_path = load_path / f"{model_name}_model.h5"
                if model_path.exists():
                    self.models[model_name] = tf.keras.models.load_model(model_path)
            else:
                model_path = load_path / f"{model_name}_model.pkl"
                if model_path.exists():
                    self.models[model_name] = joblib.load(model_path)
        
        # Load metrics
        metrics_path = load_path / "model_metrics.pkl"
        if metrics_path.exists():
            with open(metrics_path, 'rb') as f:
                self.model_metrics = pickle.load(f)
        
        # Load feature importance
        importance_path = load_path / "feature_importance.pkl"
        if importance_path.exists():
            with open(importance_path, 'rb') as f:
                self.feature_importance = pickle.load(f)
        
        logger.info(f"Models loaded from {load_path}")
    
    def get_best_model(self, metric: str = "accuracy") -> Tuple[str, Any]:
        """Get the best performing model based on a metric."""
        best_model_name = None
        best_score = -np.inf
        
        for model_name, metrics in self.model_metrics.items():
            if metric in metrics:
                score = metrics[metric]
                if score > best_score:
                    best_score = score
                    best_model_name = model_name
        
        if best_model_name:
            return best_model_name, self.models[best_model_name]
        else:
            raise ValueError(f"No model found with metric {metric}")

if __name__ == "__main__":
    # Example usage
    trainer = MLTrainer()
    
    # Create sample data
    np.random.seed(42)
    X_train = pd.DataFrame(np.random.randn(1000, 50))
    y_train = pd.Series(np.random.randint(0, 2, 1000))
    X_test = pd.DataFrame(np.random.randn(200, 50))
    y_test = pd.Series(np.random.randint(0, 2, 200))
    
    # Train models
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    print("Training completed!")
    for model_name, result in results.items():
        print(f"{model_name}: {result['metrics']}")
