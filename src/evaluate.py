"""
Model evaluation module for ML Market Predictor.

This module provides comprehensive model evaluation capabilities including
performance metrics, cross-validation, and financial-specific evaluations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

from .config import get_config

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Comprehensive model evaluation for financial ML models.
    """
    
    def __init__(self, config=None):
        """
        Initialize model evaluator.
        
        Args:
            config: Configuration object (optional)
        """
        self.config = config or get_config()
        self.evaluation_results = {}
        
    def evaluate_models(self, 
                       models: Dict[str, Any],
                       X_test: pd.DataFrame, 
                       y_test: pd.Series,
                       problem_type: str = "classification") -> Dict[str, Dict]:
        """
        Evaluate multiple models comprehensively.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test target
            problem_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with evaluation results for each model
        """
        results = {}
        
        for model_name, model in models.items():
            try:
                logger.info(f"Evaluating {model_name}...")
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = None
                
                if hasattr(model, 'predict_proba') and problem_type == "classification":
                    y_pred_proba = model.predict_proba(X_test)
                
                # Calculate comprehensive metrics
                metrics = self._calculate_comprehensive_metrics(
                    y_test, y_pred, y_pred_proba, problem_type
                )
                
                # Financial-specific metrics
                financial_metrics = self._calculate_financial_metrics(
                    y_test, y_pred, problem_type
                )
                
                # Cross-validation
                cv_scores = self._cross_validate_model(model, X_test, y_test, problem_type)
                
                results[model_name] = {
                    'metrics': metrics,
                    'financial_metrics': financial_metrics,
                    'cv_scores': cv_scores,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                logger.info(f"{model_name} evaluation completed")
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                continue
        
        self.evaluation_results = results
        return results
    
    def _calculate_comprehensive_metrics(self, 
                                       y_true: np.ndarray, 
                                       y_pred: np.ndarray, 
                                       y_pred_proba: Optional[np.ndarray],
                                       problem_type: str) -> Dict:
        """Calculate comprehensive performance metrics."""
        metrics = {}
        
        if problem_type == "classification":
            # Basic classification metrics
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted')
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            metrics['confusion_matrix'] = cm.tolist()
            
            # ROC AUC
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                metrics['auc_roc'] = auc(fpr, tpr)
                metrics['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
            
            # Precision-Recall curve
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
                metrics['auc_pr'] = auc(recall, precision)
                metrics['pr_curve'] = {'precision': precision.tolist(), 'recall': recall.tolist()}
            
        else:
            # Regression metrics
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['r2'] = r2_score(y_true, y_pred)
            
            # Additional regression metrics
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            metrics['mape'] = mape
            
            # Residuals analysis
            residuals = y_true - y_pred
            metrics['residuals_mean'] = np.mean(residuals)
            metrics['residuals_std'] = np.std(residuals)
            metrics['residuals_skew'] = self._calculate_skewness(residuals)
            metrics['residuals_kurtosis'] = self._calculate_kurtosis(residuals)
        
        return metrics
    
    def _calculate_financial_metrics(self, 
                                   y_true: np.ndarray, 
                                   y_pred: np.ndarray,
                                   problem_type: str) -> Dict:
        """Calculate financial-specific metrics."""
        financial_metrics = {}
        
        if problem_type == "classification":
            # Trading strategy simulation
            financial_metrics.update(self._simulate_trading_strategy(y_true, y_pred))
            
            # Hit rate and win/loss analysis
            financial_metrics['hit_rate'] = np.mean(y_pred == y_true)
            
            # Directional accuracy
            financial_metrics['directional_accuracy'] = np.mean(
                np.sign(y_pred) == np.sign(y_true)
            )
            
        else:
            # Regression financial metrics
            # Sharpe ratio of predictions
            returns_pred = y_pred
            returns_true = y_true
            
            if len(returns_pred) > 1:
                sharpe_pred = np.mean(returns_pred) / np.std(returns_pred) * np.sqrt(252)
                sharpe_true = np.mean(returns_true) / np.std(returns_true) * np.sqrt(252)
                
                financial_metrics['sharpe_pred'] = sharpe_pred
                financial_metrics['sharpe_true'] = sharpe_true
                financial_metrics['sharpe_ratio'] = sharpe_pred / sharpe_true if sharpe_true != 0 else 0
            
            # Information ratio
            excess_returns = returns_pred - returns_true
            if len(excess_returns) > 1:
                information_ratio = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
                financial_metrics['information_ratio'] = information_ratio
        
        return financial_metrics
    
    def _simulate_trading_strategy(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Simulate a simple trading strategy based on predictions."""
        # Simple strategy: buy when predicted up, sell when predicted down
        positions = np.where(y_pred == 1, 1, -1)  # 1 for long, -1 for short
        
        # Calculate returns (assuming equal weight)
        returns = positions * y_true
        
        # Calculate strategy metrics
        total_return = np.sum(returns)
        win_rate = np.mean(returns > 0)
        avg_win = np.mean(returns[returns > 0]) if np.any(returns > 0) else 0
        avg_loss = np.mean(returns[returns < 0]) if np.any(returns < 0) else 0
        
        # Sharpe ratio
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative_returns = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = cumulative_returns - running_max
        max_drawdown = np.min(drawdown)
        
        return {
            'total_return': total_return,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'num_trades': len(returns)
        }
    
    def _cross_validate_model(self, 
                            model: Any, 
                            X: pd.DataFrame, 
                            y: pd.Series,
                            problem_type: str) -> Dict:
        """Perform cross-validation with time series split."""
        # Use TimeSeriesSplit for financial data
        tscv = TimeSeriesSplit(n_splits=3)
        
        if problem_type == "classification":
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        else:
            scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        cv_scores = {}
        
        for score in scoring:
            try:
                scores = cross_val_score(model, X, y, cv=tscv, scoring=score)
                cv_scores[score] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores.tolist()
                }
            except Exception as e:
                logger.warning(f"Could not calculate {score}: {e}")
                continue
        
        return cv_scores
    
    def compare_models(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """Compare multiple models and return comparison DataFrame."""
        comparison_data = []
        
        for model_name, result in results.items():
            row = {'Model': model_name}
            
            # Add basic metrics
            metrics = result.get('metrics', {})
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    row[metric] = value
            
            # Add financial metrics
            financial_metrics = result.get('financial_metrics', {})
            for metric, value in financial_metrics.items():
                if isinstance(value, (int, float)):
                    row[f"financial_{metric}"] = value
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def plot_model_comparison(self, 
                            results: Dict[str, Dict],
                            save_path: Optional[str] = None) -> None:
        """Plot comprehensive model comparison."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # 1. Accuracy comparison
        ax1 = axes[0, 0]
        models = list(results.keys())
        accuracies = [results[model]['metrics'].get('accuracy', 0) for model in models]
        ax1.bar(models, accuracies, color='skyblue', alpha=0.7)
        ax1.set_title('Model Accuracy')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. F1 Score comparison
        ax2 = axes[0, 1]
        f1_scores = [results[model]['metrics'].get('f1', 0) for model in models]
        ax2.bar(models, f1_scores, color='lightgreen', alpha=0.7)
        ax2.set_title('F1 Score')
        ax2.set_ylabel('F1 Score')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. ROC Curve (if available)
        ax3 = axes[1, 0]
        for model_name, result in results.items():
            roc_curve_data = result['metrics'].get('roc_curve')
            if roc_curve_data:
                fpr = roc_curve_data['fpr']
                tpr = roc_curve_data['tpr']
                auc_score = result['metrics'].get('auc_roc', 0)
                ax3.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})')
        
        ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate')
        ax3.set_title('ROC Curves')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Financial metrics
        ax4 = axes[1, 1]
        financial_metrics = ['hit_rate', 'directional_accuracy']
        x = np.arange(len(models))
        width = 0.35
        
        for i, metric in enumerate(financial_metrics):
            values = [results[model]['financial_metrics'].get(metric, 0) for model in models]
            ax4.bar(x + i*width, values, width, label=metric, alpha=0.7)
        
        ax4.set_xlabel('Models')
        ax4.set_ylabel('Score')
        ax4.set_title('Financial Metrics')
        ax4.set_xticks(x + width/2)
        ax4.set_xticklabels(models, rotation=45)
        ax4.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrices(self, 
                              results: Dict[str, Dict],
                              save_path: Optional[str] = None) -> None:
        """Plot confusion matrices for all models."""
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, result) in enumerate(results.items()):
            cm = result['metrics'].get('confusion_matrix')
            if cm is not None:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{model_name} Confusion Matrix')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, 
                       results: Dict[str, Dict],
                       save_path: Optional[str] = None) -> str:
        """Generate comprehensive evaluation report."""
        report = []
        report.append("# ML Market Predictor - Model Evaluation Report")
        report.append("=" * 60)
        report.append("")
        
        # Model comparison table
        comparison_df = self.compare_models(results)
        report.append("## Model Performance Comparison")
        report.append("")
        report.append(comparison_df.to_string(index=False))
        report.append("")
        
        # Individual model details
        for model_name, result in results.items():
            report.append(f"## {model_name} Detailed Results")
            report.append("")
            
            # Metrics
            metrics = result.get('metrics', {})
            report.append("### Performance Metrics")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    report.append(f"- **{metric}**: {value:.4f}")
            report.append("")
            
            # Financial metrics
            financial_metrics = result.get('financial_metrics', {})
            if financial_metrics:
                report.append("### Financial Metrics")
                for metric, value in financial_metrics.items():
                    if isinstance(value, (int, float)):
                        report.append(f"- **{metric}**: {value:.4f}")
                report.append("")
            
            # Cross-validation
            cv_scores = result.get('cv_scores', {})
            if cv_scores:
                report.append("### Cross-Validation Scores")
                for metric, scores in cv_scores.items():
                    report.append(f"- **{metric}**: {scores['mean']:.4f} ± {scores['std']:.4f}")
                report.append("")
        
        # Best model recommendation
        if results:
            best_model = max(results.keys(), 
                           key=lambda x: results[x]['metrics'].get('accuracy', 0))
            report.append("## Recommendation")
            report.append(f"**Best performing model**: {best_model}")
            report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
        
        return report_text
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data."""
        if len(data) < 3:
            return 0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data."""
        if len(data) < 4:
            return 0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3

if __name__ == "__main__":
    # Example usage
    evaluator = ModelEvaluator()
    
    # Create sample results
    results = {
        'model1': {
            'metrics': {'accuracy': 0.85, 'f1': 0.82, 'auc_roc': 0.88},
            'financial_metrics': {'hit_rate': 0.75, 'directional_accuracy': 0.80},
            'cv_scores': {'accuracy': {'mean': 0.83, 'std': 0.02}}
        },
        'model2': {
            'metrics': {'accuracy': 0.82, 'f1': 0.79, 'auc_roc': 0.85},
            'financial_metrics': {'hit_rate': 0.72, 'directional_accuracy': 0.78},
            'cv_scores': {'accuracy': {'mean': 0.80, 'std': 0.03}}
        }
    }
    
    # Generate comparison
    comparison_df = evaluator.compare_models(results)
    print("Model Comparison:")
    print(comparison_df)
    
    # Generate report
    report = evaluator.generate_report(results)
    print("\nEvaluation Report:")
    print(report)
