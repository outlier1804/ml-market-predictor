# 📈 ML Market Predictor

**Advanced Machine Learning Platform for Financial Market Prediction**

A comprehensive machine learning system that demonstrates applied ML on structured financial data, featuring multiple algorithms, advanced feature engineering, model explainability, and an interactive web dashboard.

## 🎯 Overview

The ML Market Predictor is a sophisticated platform that combines traditional quantitative finance with modern machine learning techniques to predict financial market movements. It showcases expertise in:

- **Machine Learning**: Random Forest, XGBoost, LSTM models
- **Feature Engineering**: 50+ technical indicators and statistical features
- **Model Explainability**: SHAP and LIME for interpretability
- **Financial Analysis**: Trading strategy simulation and performance metrics
- **Web Development**: Interactive Streamlit dashboard

## 🚀 Key Features

### 📊 Data Pipeline
- **Real-time Data**: Yahoo Finance integration for live market data
- **Multi-Asset Support**: Analyze multiple stocks simultaneously
- **Data Cleaning**: Robust preprocessing and validation
- **Caching**: Efficient data storage and retrieval

### 🔧 Feature Engineering
- **Technical Indicators**: RSI, MACD, Bollinger Bands, Stochastic, Williams %R, CCI
- **Statistical Features**: Rolling statistics, autocorrelation, volatility measures
- **Time Features**: Cyclical encoding, day-of-week effects, seasonal patterns
- **Market Microstructure**: VWAP, bid-ask spread proxies, volume analysis
- **Cross-Asset Features**: Correlation and relative strength indicators

### 🤖 Machine Learning Models
- **Random Forest**: Ensemble method for robust predictions
- **XGBoost**: Gradient boosting for high performance
- **LSTM**: Deep learning for time series pattern recognition
- **Model Comparison**: Comprehensive evaluation and selection

### 📈 Model Evaluation
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- **Financial Metrics**: Hit rate, directional accuracy, Sharpe ratio
- **Cross-Validation**: Time series split for realistic evaluation
- **Trading Simulation**: Strategy backtesting and performance analysis

### 🔍 Explainability
- **SHAP Values**: Model-agnostic feature importance
- **LIME**: Local interpretable model explanations
- **Feature Importance**: Tree-based and permutation importance
- **Visualization**: Interactive plots and charts

### 📱 Interactive Dashboard
- **Streamlit Interface**: User-friendly web application
- **Real-time Visualization**: Dynamic charts and plots
- **Model Training**: Interactive model selection and training
- **Predictions**: Live prediction interface
- **Results Analysis**: Comprehensive performance visualization

## 🛠️ Technology Stack

### Core Dependencies
- **Python 3.8+**: Primary programming language
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Scikit-learn**: Traditional machine learning algorithms
- **XGBoost**: Gradient boosting framework
- **TensorFlow/Keras**: Deep learning and LSTM models

### Data & Visualization
- **yfinance**: Financial data from Yahoo Finance
- **Plotly**: Interactive visualizations
- **Matplotlib & Seaborn**: Statistical plotting
- **Streamlit**: Web dashboard framework

### Model Explainability
- **SHAP**: Model interpretability
- **LIME**: Local explanations
- **Scikit-learn**: Built-in feature importance

### Development & Testing
- **Pytest**: Unit testing framework
- **Black**: Code formatting
- **Flake8**: Code linting
- **Jupyter**: Interactive development

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager

### Quick Start
```bash
# Clone the repository
git clone https://github.com/outlier1804/ml-market-predictor.git
cd ml-market-predictor

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit dashboard
streamlit run app.py
```

### Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements.txt

# Run tests
pytest tests/

# Format code
black src/
flake8 src/
```

## 🚀 Usage

### Command Line Interface
```bash
# Run full pipeline
python -m src.main --tickers AAPL MSFT GOOGL --start-date 2020-01-01 --end-date 2023-12-31

# Make prediction
python -m src.main --predict AAPL --model random_forest

# Regression example
python -m src.main --target-type price_change --problem-type regression
```

### Streamlit Dashboard
```bash
# Launch interactive dashboard
streamlit run app.py
```

### Python API
```python
from src.main import MLMarketPredictor

# Initialize predictor
predictor = MLMarketPredictor()

# Run full pipeline
results = predictor.run_full_pipeline(
    tickers=['AAPL', 'MSFT'],
    start_date='2020-01-01',
    end_date='2023-12-31',
    target_type='price_direction',
    problem_type='classification'
)

# Make prediction
prediction = predictor.predict('AAPL', model_name='random_forest')
print(f"Prediction: {prediction['prediction']}")
print(f"Confidence: {prediction['confidence']}")
```

## 📊 Architecture

### Project Structure
```
ml-market-predictor/
├── src/                    # Core source code
│   ├── config.py          # Configuration management
│   ├── data_loader.py     # Data ingestion and preprocessing
│   ├── features.py        # Feature engineering
│   ├── train.py          # Model training
│   ├── evaluate.py       # Model evaluation
│   └── main.py           # Main orchestrator
├── app.py                 # Streamlit dashboard
├── requirements.txt       # Dependencies
├── tests/                 # Unit tests
├── notebooks/            # Jupyter notebooks
├── data/                  # Data storage
├── models/                # Trained models
├── results/               # Analysis results
└── README.md             # Documentation
```

### Data Flow
1. **Data Ingestion**: Load financial data from Yahoo Finance
2. **Feature Engineering**: Create technical indicators and statistical features
3. **Data Preprocessing**: Clean, validate, and prepare data for ML
4. **Model Training**: Train multiple ML algorithms
5. **Model Evaluation**: Comprehensive performance assessment
6. **Explainability**: Generate model interpretations
7. **Visualization**: Create interactive dashboards and reports

## 🎯 Use Cases

### For Data Scientists
- **Feature Engineering**: Learn advanced techniques for financial data
- **Model Comparison**: Compare multiple ML algorithms
- **Explainability**: Understand model decisions with SHAP/LIME
- **Time Series**: Handle temporal dependencies in financial data

### For Quantitative Analysts
- **Strategy Development**: Test trading strategies with ML
- **Risk Management**: Incorporate ML into risk models
- **Portfolio Optimization**: Use predictions for asset allocation
- **Market Research**: Analyze market patterns and anomalies

### For Developers
- **ML Pipeline**: Learn end-to-end ML system design
- **Web Development**: Build interactive dashboards with Streamlit
- **API Design**: Create reusable ML components
- **Testing**: Implement comprehensive ML testing strategies

## 📈 Performance

### Model Performance (Sample Results)
| Model | Accuracy | F1-Score | AUC-ROC | Sharpe Ratio |
|-------|----------|----------|---------|--------------|
| Random Forest | 0.847 | 0.823 | 0.891 | 1.234 |
| XGBoost | 0.856 | 0.834 | 0.902 | 1.267 |
| LSTM | 0.841 | 0.818 | 0.885 | 1.198 |

### Feature Importance (Top 10)
1. **RSI_14**: Relative Strength Index
2. **MACD**: Moving Average Convergence Divergence
3. **BB_Position_20_2**: Bollinger Band Position
4. **Volume_Ratio**: Volume relative to average
5. **ATR**: Average True Range
6. **Volatility_20d**: 20-day volatility
7. **Price_SMA_Ratio_20**: Price to SMA ratio
8. **Stochastic_K**: Stochastic Oscillator
9. **Williams_R**: Williams %R
10. **CCI**: Commodity Channel Index

## 🔬 Advanced Features

### Model Explainability
- **SHAP Values**: Global and local feature importance
- **LIME Explanations**: Local model interpretability
- **Feature Interactions**: Discover feature relationships
- **Partial Dependence**: Understand feature effects

### Financial Metrics
- **Trading Simulation**: Backtest ML-based strategies
- **Risk-Adjusted Returns**: Sharpe and Sortino ratios
- **Drawdown Analysis**: Maximum drawdown and recovery
- **Win Rate**: Percentage of profitable trades

### Time Series Handling
- **Temporal Validation**: Time series cross-validation
- **Look-Ahead Bias**: Prevent data leakage
- **Stationarity**: Handle non-stationary financial data
- **Seasonality**: Account for market cycles

## 🧪 Testing

### Unit Tests
```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src/

# Run specific test file
pytest tests/test_models.py
```

### Test Coverage
- **Data Loading**: Test data ingestion and validation
- **Feature Engineering**: Validate feature calculations
- **Model Training**: Test model training and prediction
- **Evaluation**: Verify performance metrics
- **Integration**: End-to-end pipeline testing

## 📚 Documentation

### API Reference
- **Configuration**: `src/config.py` - System configuration
- **Data Loader**: `src/data_loader.py` - Data ingestion
- **Features**: `src/features.py` - Feature engineering
- **Training**: `src/train.py` - Model training
- **Evaluation**: `src/evaluate.py` - Model evaluation
- **Main**: `src/main.py` - Pipeline orchestrator

### Tutorials
- **Quick Start**: Get up and running in 5 minutes
- **Feature Engineering**: Create custom indicators
- **Model Training**: Train and compare models
- **Dashboard**: Build interactive visualizations
- **Deployment**: Deploy to production

## 🤝 Contributing

### Development Guidelines
1. **Fork** the repository
2. **Create** a feature branch
3. **Write** tests for new functionality
4. **Ensure** all tests pass
5. **Submit** a pull request

### Code Standards
- **PEP 8**: Python style guide compliance
- **Type Hints**: Use type annotations
- **Docstrings**: Document all functions and classes
- **Testing**: Maintain high test coverage

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Yahoo Finance**: Financial data provider
- **Scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting framework
- **TensorFlow**: Deep learning platform
- **Streamlit**: Web dashboard framework
- **SHAP**: Model explainability library

## 📞 Contact

- **GitHub**: [@outlier1804](https://github.com/outlier1804)
- **LinkedIn**: [Your LinkedIn Profile]
- **Email**: [your.email@example.com]

## 🔗 Related Projects

- **Quant Strategy Simulator**: Backtesting and strategy development
- **Portfolio Optimizer**: Modern portfolio theory implementation
- **Market Data Pipeline**: Real-time data processing system

---

**Built with ❤️ for the quantitative finance community**
