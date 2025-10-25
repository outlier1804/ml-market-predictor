"""
Streamlit Dashboard for ML Market Predictor.

This module provides an interactive web dashboard for the ML Market Predictor,
allowing users to explore data, train models, and make predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import MLMarketPredictor
from src.config import get_config
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="ML Market Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 ML Market Predictor</h1>', unsafe_allow_html=True)
    st.markdown("**Advanced Machine Learning for Financial Market Prediction**")
    
    # Sidebar
    st.sidebar.title("🎛️ Configuration")
    
    # Initialize session state
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    
    # Sidebar configuration
    st.sidebar.subheader("📊 Data Configuration")
    
    # Ticker selection
    default_tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    tickers = st.sidebar.multiselect(
        "Select Tickers",
        options=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
        default=default_tickers
    )
    
    # Date range
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=pd.to_datetime('2020-01-01'))
    with col2:
        end_date = st.date_input("End Date", value=pd.to_datetime('2023-12-31'))
    
    # Model configuration
    st.sidebar.subheader("🤖 Model Configuration")
    
    target_type = st.sidebar.selectbox(
        "Target Type",
        options=['price_direction', 'price_change', 'volatility'],
        help="What to predict: direction (up/down), price change, or volatility"
    )
    
    problem_type = st.sidebar.selectbox(
        "Problem Type",
        options=['classification', 'regression'],
        help="Machine learning problem type"
    )
    
    # Model selection
    models_to_train = st.sidebar.multiselect(
        "Models to Train",
        options=['random_forest', 'xgboost', 'lstm'],
        default=['random_forest', 'xgboost']
    )
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏠 Home", "📊 Data Explorer", "🤖 Model Training", "📈 Predictions", "📋 Results"
    ])
    
    with tab1:
        show_home_tab()
    
    with tab2:
        show_data_explorer_tab(tickers, start_date, end_date)
    
    with tab3:
        show_training_tab(tickers, start_date, end_date, target_type, problem_type, models_to_train)
    
    with tab4:
        show_predictions_tab()
    
    with tab5:
        show_results_tab()

def show_home_tab():
    """Display the home tab."""
    st.markdown("## 🚀 Welcome to ML Market Predictor")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 What This Tool Does
        
        **ML Market Predictor** is an advanced machine learning platform for financial market prediction that includes:
        
        - **📊 Data Ingestion**: Real-time financial data from Yahoo Finance
        - **🔧 Feature Engineering**: 50+ technical indicators and statistical features
        - **🤖 Multiple ML Models**: Random Forest, XGBoost, and LSTM
        - **📈 Model Evaluation**: Comprehensive performance metrics
        - **🔍 Explainability**: SHAP and LIME for model interpretation
        - **📱 Interactive Dashboard**: Streamlit-based web interface
        
        ### 🎯 Key Features
        
        - **Multi-Asset Analysis**: Analyze multiple stocks simultaneously
        - **Advanced Features**: Technical indicators, statistical features, time-based features
        - **Model Comparison**: Compare multiple ML algorithms
        - **Financial Metrics**: Trading strategy simulation and performance metrics
        - **Real-time Predictions**: Make predictions for any stock
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Quick Start Guide
        
        1. **📊 Data Explorer**: Explore historical data and technical indicators
        2. **🤖 Model Training**: Train ML models on your selected data
        3. **📈 Predictions**: Make predictions for specific stocks
        4. **📋 Results**: View comprehensive model performance and analysis
        
        ### 🎯 Supported Models
        
        - **Random Forest**: Ensemble method for robust predictions
        - **XGBoost**: Gradient boosting for high performance
        - **LSTM**: Deep learning for time series patterns
        
        ### 🎯 Target Variables
        
        - **Price Direction**: Predict if price will go up or down
        - **Price Change**: Predict percentage change in price
        - **Volatility**: Predict future volatility
        """)
    
    # Quick stats
    st.markdown("### 📊 Quick Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Supported Models", "3", "Random Forest, XGBoost, LSTM")
    
    with col2:
        st.metric("Technical Indicators", "50+", "RSI, MACD, Bollinger Bands, etc.")
    
    with col3:
        st.metric("Supported Assets", "Unlimited", "Any Yahoo Finance ticker")
    
    with col4:
        st.metric("Time Horizons", "Flexible", "1 day to multiple days")

def show_data_explorer_tab(tickers, start_date, end_date):
    """Display the data explorer tab."""
    st.markdown("## 📊 Data Explorer")
    
    if not tickers:
        st.warning("Please select at least one ticker in the sidebar.")
        return
    
    # Load data
    with st.spinner("Loading data..."):
        try:
            predictor = MLMarketPredictor()
            data = predictor.data_loader.load_data(tickers, str(start_date), str(end_date))
            
            if data.empty:
                st.error("No data found for the selected tickers and date range.")
                return
            
            st.success(f"Loaded data for {len(tickers)} tickers")
            
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return
    
    # Data overview
    st.subheader("📈 Data Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Records", len(data))
        st.metric("Date Range", f"{data.index[0].date()} to {data.index[-1].date()}")
    
    with col2:
        st.metric("Tickers", len(tickers))
        st.metric("Features per Ticker", len(data.columns.get_level_values(1).unique()))
    
    # Price charts
    st.subheader("📈 Price Charts")
    
    for ticker in tickers:
        if ticker in data.columns.get_level_values(0):
            ticker_data = data[ticker]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ticker_data.index,
                y=ticker_data['Close'],
                mode='lines',
                name=f'{ticker} Close Price',
                line=dict(color='blue', width=2)
            ))
            
            fig.update_layout(
                title=f'{ticker} Price Chart',
                xaxis_title='Date',
                yaxis_title='Price ($)',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Technical indicators
    st.subheader("🔧 Technical Indicators")
    
    if st.checkbox("Show Technical Indicators"):
        try:
            features = predictor.feature_engineer.create_all_features(data)
            
            # Show feature summary
            st.write("**Feature Summary:**")
            feature_summary = pd.DataFrame({
                'Feature Type': ['Technical Indicators', 'Statistical Features', 'Time Features', 'Microstructure Features'],
                'Count': [
                    len([col for col in features.columns.get_level_values(1) if any(ind in col for ind in ['sma', 'ema', 'rsi', 'macd', 'bb'])]),
                    len([col for col in features.columns.get_level_values(1) if any(stat in col for stat in ['std', 'skew', 'kurt', 'mean'])]),
                    len([col for col in features.columns.get_level_values(1) if any(time in col for time in ['day', 'month', 'year', 'quarter'])]),
                    len([col for col in features.columns.get_level_values(1) if any(micro in col for micro in ['volatility', 'vwap', 'spread'])]),
                ]
            })
            
            st.dataframe(feature_summary)
            
            # Feature correlation heatmap
            if len(tickers) == 1:
                ticker = tickers[0]
                if ticker in features.columns.get_level_values(0):
                    ticker_features = features[ticker]
                    
                    # Select numeric columns only
                    numeric_cols = ticker_features.select_dtypes(include=[np.number]).columns
                    correlation_matrix = ticker_features[numeric_cols].corr()
                    
                    fig = px.imshow(
                        correlation_matrix,
                        title=f'{ticker} Feature Correlation Matrix',
                        color_continuous_scale='RdBu_r'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error creating features: {e}")

def show_training_tab(tickers, start_date, end_date, target_type, problem_type, models_to_train):
    """Display the model training tab."""
    st.markdown("## 🤖 Model Training")
    
    if not tickers:
        st.warning("Please select at least one ticker in the sidebar.")
        return
    
    if not models_to_train:
        st.warning("Please select at least one model to train in the sidebar.")
        return
    
    # Training configuration
    st.subheader("⚙️ Training Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write(f"**Tickers:** {', '.join(tickers)}")
    with col2:
        st.write(f"**Target:** {target_type}")
    with col3:
        st.write(f"**Problem Type:** {problem_type}")
    
    # Start training
    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Training models... This may take a few minutes."):
            try:
                # Initialize predictor
                predictor = MLMarketPredictor()
                
                # Update config with selected models
                predictor.config.model.models = models_to_train
                
                # Run pipeline
                results = predictor.run_full_pipeline(
                    tickers=tickers,
                    start_date=str(start_date),
                    end_date=str(end_date),
                    target_type=target_type,
                    problem_type=problem_type
                )
                
                # Store results in session state
                st.session_state.predictor = predictor
                st.session_state.results = results
                st.session_state.models_trained = True
                
                st.success("✅ Training completed successfully!")
                
                # Show quick results
                st.subheader("📊 Quick Results")
                
                comparison_df = predictor.get_model_comparison()
                st.dataframe(comparison_df)
                
                # Best model
                best_model, _ = predictor.trainer.get_best_model()
                st.success(f"🏆 Best Model: {best_model}")
                
            except Exception as e:
                st.error(f"Training failed: {e}")
                logger.error(f"Training error: {e}")

def show_predictions_tab():
    """Display the predictions tab."""
    st.markdown("## 📈 Make Predictions")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first in the Model Training tab.")
        return
    
    predictor = st.session_state.predictor
    
    # Prediction form
    st.subheader("🎯 Prediction Form")
    
    col1, col2 = st.columns(2)
    
    with col1:
        prediction_ticker = st.selectbox(
            "Select Ticker for Prediction",
            options=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ']
        )
    
    with col2:
        model_choice = st.selectbox(
            "Select Model",
            options=list(predictor.models.keys()),
            help="Choose which trained model to use for prediction"
        )
    
    # Date range for prediction data
    col1, col2 = st.columns(2)
    with col1:
        pred_start_date = st.date_input("Prediction Data Start", value=pd.to_datetime('2023-01-01'))
    with col2:
        pred_end_date = st.date_input("Prediction Data End", value=pd.to_datetime('2023-12-31'))
    
    # Make prediction
    if st.button("🔮 Make Prediction", type="primary"):
        with st.spinner("Making prediction..."):
            try:
                prediction = predictor.predict(
                    ticker=prediction_ticker,
                    model_name=model_choice,
                    start_date=str(pred_start_date),
                    end_date=str(pred_end_date)
                )
                
                # Display results
                st.success("✅ Prediction completed!")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Ticker", prediction['ticker'])
                with col2:
                    st.metric("Model", prediction['model'])
                with col3:
                    prediction_value = "Up" if prediction['prediction'] == 1 else "Down"
                    st.metric("Prediction", prediction_value)
                with col4:
                    if prediction['confidence']:
                        st.metric("Confidence", f"{prediction['confidence']:.2%}")
                
                # Additional details
                st.subheader("📊 Prediction Details")
                
                details_df = pd.DataFrame({
                    'Metric': ['Ticker', 'Model', 'Prediction', 'Confidence', 'Timestamp'],
                    'Value': [
                        prediction['ticker'],
                        prediction['model'],
                        prediction_value,
                        f"{prediction['confidence']:.2%}" if prediction['confidence'] else "N/A",
                        str(prediction['timestamp'])
                    ]
                })
                
                st.dataframe(details_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                logger.error(f"Prediction error: {e}")

def show_results_tab():
    """Display the results tab."""
    st.markdown("## 📋 Model Results & Analysis")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first in the Model Training tab.")
        return
    
    predictor = st.session_state.predictor
    results = st.session_state.results
    
    # Model comparison
    st.subheader("📊 Model Performance Comparison")
    
    comparison_df = predictor.get_model_comparison()
    st.dataframe(comparison_df, use_container_width=True)
    
    # Detailed results for each model
    st.subheader("🔍 Detailed Model Analysis")
    
    for model_name, result in predictor.evaluation_results.items():
        with st.expander(f"📈 {model_name.upper()} Results"):
            
            # Performance metrics
            st.write("**Performance Metrics:**")
            metrics = result.get('metrics', {})
            metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
            st.dataframe(metrics_df, use_container_width=True)
            
            # Financial metrics
            financial_metrics = result.get('financial_metrics', {})
            if financial_metrics:
                st.write("**Financial Metrics:**")
                financial_df = pd.DataFrame(list(financial_metrics.items()), columns=['Metric', 'Value'])
                st.dataframe(financial_df, use_container_width=True)
            
            # Cross-validation scores
            cv_scores = result.get('cv_scores', {})
            if cv_scores:
                st.write("**Cross-Validation Scores:**")
                cv_df = pd.DataFrame([
                    {'Metric': metric, 'Mean': scores['mean'], 'Std': scores['std']}
                    for metric, scores in cv_scores.items()
                ])
                st.dataframe(cv_df, use_container_width=True)
    
    # Feature importance
    st.subheader("🔍 Feature Importance")
    
    if hasattr(predictor.feature_engineer, 'feature_importance') and predictor.feature_engineer.feature_importance:
        importance_data = predictor.feature_engineer.feature_importance
        
        for model_name, importance_dict in importance_data.items():
            if importance_dict:
                st.write(f"**{model_name.upper()} Feature Importance (Top 10):**")
                
                # Sort by importance
                sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:10]
                
                importance_df = pd.DataFrame(sorted_features, columns=['Feature', 'Importance'])
                
                # Create bar chart
                fig = px.bar(
                    importance_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title=f'{model_name.upper()} Feature Importance',
                    color='Importance',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
    
    # Download results
    st.subheader("💾 Download Results")
    
    if st.button("📥 Download Evaluation Report"):
        try:
            report = predictor.evaluator.generate_report(predictor.evaluation_results)
            
            st.download_button(
                label="📄 Download Report",
                data=report,
                file_name="ml_market_predictor_report.md",
                mime="text/markdown"
            )
        except Exception as e:
            st.error(f"Error generating report: {e}")

if __name__ == "__main__":
    main()
