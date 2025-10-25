"""
Main application module for ML Market Predictor.

This module provides the main entry point and orchestrates the entire
machine learning pipeline for financial market prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .config import get_config
from .data_loader import DataLoader
from .features import FeatureEngineer
from .train import MLTrainer
from .evaluate import ModelEvaluator

logger = logging.getLogger(__name__)

class MLMarketPredictor:
    """
    Main orchestrator for the ML Market Predictor pipeline.
    """
    
    def __init__(self, config=None):
        """
        Initialize the ML Market Predictor.
        
        Args:
            config: Configuration object (optional)
        """
        self.config = config or get_config()
        self.data_loader = DataLoader(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.trainer = MLTrainer(self.config)
        self.evaluator = ModelEvaluator(self.config)
        
        # Pipeline state
        self.raw_data = None
        self.features = None
        self.models = {}
        self.evaluation_results = {}
        
    def run_full_pipeline(self, 
                         tickers: Optional[List[str]] = None,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         target_type: str = "price_direction",
                         problem_type: str = "classification") -> Dict[str, Any]:
        """
        Run the complete ML pipeline.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date for data
            end_date: End date for data
            target_type: Type of target variable
            problem_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with pipeline results
        """
        logger.info("Starting ML Market Predictor pipeline...")
        
        try:
            # Step 1: Load data
            logger.info("Step 1: Loading data...")
            self.raw_data = self.data_loader.load_data(tickers, start_date, end_date)
            logger.info(f"Loaded data shape: {self.raw_data.shape}")
            
            # Step 2: Create features
            logger.info("Step 2: Creating features...")
            self.features = self.feature_engineer.create_all_features(self.raw_data)
            logger.info(f"Created features shape: {self.features.shape}")
            
            # Step 3: Prepare ML data
            logger.info("Step 3: Preparing ML data...")
            X_train, X_test, y_train, y_test = self.data_loader.prepare_ml_data(
                self.features, target_type
            )
            logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
            
            # Step 4: Feature selection and scaling
            logger.info("Step 4: Feature selection and scaling...")
            X_train_selected = self.feature_engineer.select_features(X_train, y_train)
            X_test_selected = X_test[X_train_selected.columns]
            
            X_train_scaled, X_test_scaled = self.feature_engineer.scale_features(
                X_train_selected, X_test_selected
            )
            
            # Step 5: Train models
            logger.info("Step 5: Training models...")
            training_results = self.trainer.train_all_models(
                X_train_scaled, y_train, X_test_scaled, y_test, problem_type
            )
            self.models = {name: result['model'] for name, result in training_results.items()}
            
            # Step 6: Evaluate models
            logger.info("Step 6: Evaluating models...")
            self.evaluation_results = self.evaluator.evaluate_models(
                self.models, X_test_scaled, y_test, problem_type
            )
            
            # Step 7: Generate explainability
            logger.info("Step 7: Generating model explainability...")
            for model_name, model in self.models.items():
                try:
                    explainability = self.trainer.create_explainability(
                        model, X_test_scaled, model_name
                    )
                    if explainability:
                        logger.info(f"Created explainability for {model_name}")
                except Exception as e:
                    logger.warning(f"Could not create explainability for {model_name}: {e}")
            
            # Step 8: Save results
            logger.info("Step 8: Saving results...")
            self._save_pipeline_results()
            
            logger.info("Pipeline completed successfully!")
            
            return {
                'raw_data': self.raw_data,
                'features': self.features,
                'models': self.models,
                'evaluation_results': self.evaluation_results,
                'training_results': training_results
            }
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
    
    def predict(self, 
                ticker: str, 
                model_name: Optional[str] = None,
                start_date: Optional[str] = None,
                end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Make predictions for a specific ticker.
        
        Args:
            ticker: Ticker symbol to predict
            model_name: Specific model to use (optional)
            start_date: Start date for prediction data
            end_date: End date for prediction data
            
        Returns:
            Dictionary with predictions and confidence
        """
        if not self.models:
            raise ValueError("No trained models available. Run pipeline first.")
        
        # Use best model if not specified
        if model_name is None:
            model_name, _ = self.trainer.get_best_model()
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        # Load recent data for prediction
        prediction_data = self.data_loader.load_data([ticker], start_date, end_date)
        features = self.feature_engineer.create_all_features(prediction_data)
        
        # Prepare features (same as training)
        X, _ = self.data_loader._extract_features_and_target(features)
        
        # Select and scale features
        X_selected = X[self.feature_engineer.feature_importance.get('random_forest', {}).keys()]
        X_scaled = self.feature_engineer.scalers['standard'].transform(X_selected)
        
        # Make prediction
        model = self.models[model_name]
        prediction = model.predict(X_scaled[-1:])  # Latest prediction
        
        # Get confidence if available
        confidence = None
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X_scaled[-1:])
            confidence = probabilities.max()
        
        return {
            'ticker': ticker,
            'model': model_name,
            'prediction': prediction[0],
            'confidence': confidence,
            'timestamp': pd.Timestamp.now()
        }
    
    def _save_pipeline_results(self):
        """Save pipeline results to disk."""
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        # Save models
        self.trainer.save_models("models")
        
        # Save evaluation results
        if self.evaluation_results:
            import pickle
            with open(results_dir / "evaluation_results.pkl", 'wb') as f:
                pickle.dump(self.evaluation_results, f)
            
            # Generate and save report
            report = self.evaluator.generate_report(self.evaluation_results)
            with open(results_dir / "evaluation_report.md", 'w') as f:
                f.write(report)
        
        # Save feature importance
        if self.feature_engineer.feature_importance:
            import pickle
            with open(results_dir / "feature_importance.pkl", 'wb') as f:
                pickle.dump(self.feature_engineer.feature_importance, f)
        
        logger.info(f"Results saved to {results_dir}")
    
    def get_model_comparison(self) -> pd.DataFrame:
        """Get model comparison DataFrame."""
        if not self.evaluation_results:
            raise ValueError("No evaluation results available. Run pipeline first.")
        
        return self.evaluator.compare_models(self.evaluation_results)
    
    def plot_results(self, save_path: Optional[str] = None):
        """Plot comprehensive results."""
        if not self.evaluation_results:
            raise ValueError("No evaluation results available. Run pipeline first.")
        
        # Plot model comparison
        self.evaluator.plot_model_comparison(self.evaluation_results, save_path)
        
        # Plot confusion matrices
        self.evaluator.plot_confusion_matrices(self.evaluation_results, save_path)

def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(description='ML Market Predictor')
    parser.add_argument('--tickers', nargs='+', default=['AAPL', 'MSFT', 'GOOGL'],
                       help='Ticker symbols to analyze')
    parser.add_argument('--start-date', default='2020-01-01',
                       help='Start date for data (YYYY-MM-DD)')
    parser.add_argument('--end-date', default='2023-12-31',
                       help='End date for data (YYYY-MM-DD)')
    parser.add_argument('--target-type', default='price_direction',
                       choices=['price_direction', 'price_change', 'volatility'],
                       help='Type of target variable')
    parser.add_argument('--problem-type', default='classification',
                       choices=['classification', 'regression'],
                       help='Type of ML problem')
    parser.add_argument('--predict', type=str,
                       help='Make prediction for specific ticker')
    parser.add_argument('--model', type=str,
                       help='Model to use for prediction')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Initialize predictor
    predictor = MLMarketPredictor()
    
    if args.predict:
        # Make prediction
        try:
            prediction = predictor.predict(
                ticker=args.predict,
                model_name=args.model
            )
            print(f"Prediction for {args.predict}:")
            print(f"  Model: {prediction['model']}")
            print(f"  Prediction: {prediction['prediction']}")
            print(f"  Confidence: {prediction['confidence']}")
            print(f"  Timestamp: {prediction['timestamp']}")
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
    else:
        # Run full pipeline
        try:
            results = predictor.run_full_pipeline(
                tickers=args.tickers,
                start_date=args.start_date,
                end_date=args.end_date,
                target_type=args.target_type,
                problem_type=args.problem_type
            )
            
            # Print results summary
            print("\n" + "="*60)
            print("ML MARKET PREDICTOR - PIPELINE RESULTS")
            print("="*60)
            
            # Model comparison
            comparison_df = predictor.get_model_comparison()
            print("\nModel Performance Comparison:")
            print(comparison_df.to_string(index=False))
            
            # Best model
            best_model, _ = predictor.trainer.get_best_model()
            print(f"\nBest Model: {best_model}")
            
            # Generate plots
            predictor.plot_results("results/model_comparison.png")
            
            print(f"\nResults saved to 'results/' directory")
            print("Pipeline completed successfully!")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

if __name__ == "__main__":
    main()
