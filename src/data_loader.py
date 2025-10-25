"""
Data loading and preprocessing module for ML Market Predictor.

This module handles data ingestion, cleaning, and preprocessing for
machine learning models in financial markets.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Dict, Tuple, Optional, Union
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .config import get_config

logger = logging.getLogger(__name__)

class DataLoader:
    """
    Data loader for financial market data with preprocessing capabilities.
    """
    
    def __init__(self, config=None):
        """
        Initialize data loader.
        
        Args:
            config: Configuration object (optional)
        """
        self.config = config or get_config()
        self.data_cache = {}
        
    def load_data(self, 
                  tickers: Optional[List[str]] = None,
                  start_date: Optional[str] = None,
                  end_date: Optional[str] = None,
                  use_cache: bool = True) -> pd.DataFrame:
        """
        Load financial data for multiple tickers.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date for data
            end_date: End date for data
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with multi-level columns (ticker, price_type)
        """
        tickers = tickers or self.config.data.tickers
        start_date = start_date or self.config.data.start_date
        end_date = end_date or self.config.data.end_date
        
        # Check cache first
        cache_key = f"{'_'.join(tickers)}_{start_date}_{end_date}"
        if use_cache and cache_key in self.data_cache:
            logger.info(f"Loading {cache_key} from cache")
            return self.data_cache[cache_key]
        
        logger.info(f"Loading data for {tickers} from {start_date} to {end_date}")
        
        # Load data for each ticker
        data_dict = {}
        for ticker in tickers:
            try:
                data = self._load_single_ticker(ticker, start_date, end_date)
                if data is not None and not data.empty:
                    data_dict[ticker] = data
                    logger.info(f"Loaded {ticker}: {data.shape}")
                else:
                    logger.warning(f"No data found for {ticker}")
            except Exception as e:
                logger.error(f"Failed to load {ticker}: {e}")
                continue
        
        if not data_dict:
            raise ValueError("No data loaded for any ticker")
        
        # Combine data from all tickers
        combined_data = self._combine_ticker_data(data_dict)
        
        # Cache the data
        if use_cache:
            self.data_cache[cache_key] = combined_data
        
        return combined_data
    
    def _load_single_ticker(self, ticker: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Load data for a single ticker."""
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            
            if data.empty:
                return None
            
            # Handle yfinance data structure
            if isinstance(data.columns, pd.MultiIndex):
                # For single ticker, flatten the columns
                data.columns = data.columns.get_level_values(0)
            
            # Clean the data
            data = self._clean_data(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error loading {ticker}: {e}")
            return None
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate financial data."""
        # Remove any rows with NaN values
        data = data.dropna()
        
        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            raise ValueError(f"Missing required columns. Found: {data.columns.tolist()}")
        
        # Convert to numeric types
        for col in required_cols:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Remove any rows with NaN values after conversion
        data = data.dropna()
        
        # Remove any rows with zero or negative prices
        price_cols = ['Open', 'High', 'Low', 'Close']
        for col in price_cols:
            data = data[data[col] > 0]
        
        # Remove any rows with negative volume
        data = data[data['Volume'] >= 0]
        
        return data
    
    def _combine_ticker_data(self, data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Combine data from multiple tickers into a single DataFrame."""
        combined_data = pd.DataFrame()
        
        for ticker, data in data_dict.items():
            # Add ticker prefix to columns
            ticker_data = data.copy()
            ticker_data.columns = pd.MultiIndex.from_product(
                [[ticker], ticker_data.columns],
                names=['Ticker', 'Price']
            )
            
            if combined_data.empty:
                combined_data = ticker_data
            else:
                combined_data = pd.concat([combined_data, ticker_data], axis=1)
        
        return combined_data
    
    def create_target_variable(self, 
                              data: pd.DataFrame, 
                              target_type: str = "price_direction",
                              horizon: Optional[int] = None) -> pd.DataFrame:
        """
        Create target variable for machine learning.
        
        Args:
            data: Input data with price information
            target_type: Type of target variable ('price_direction', 'price_change', 'volatility')
            horizon: Prediction horizon in days
            
        Returns:
            DataFrame with target variable added
        """
        horizon = horizon or self.config.data.prediction_horizon
        df = data.copy()
        
        # For each ticker, create target variable
        for ticker in df.columns.get_level_values(0).unique():
            ticker_data = df[ticker]
            
            if target_type == "price_direction":
                # Binary classification: 1 if price goes up, 0 if down
                future_price = ticker_data['Close'].shift(-horizon)
                current_price = ticker_data['Close']
                df[(ticker, 'target')] = (future_price > current_price).astype(int)
                
            elif target_type == "price_change":
                # Regression: percentage change in price
                future_price = ticker_data['Close'].shift(-horizon)
                current_price = ticker_data['Close']
                df[(ticker, 'target')] = (future_price - current_price) / current_price
                
            elif target_type == "volatility":
                # Regression: future volatility
                future_returns = ticker_data['Close'].pct_change().shift(-horizon)
                df[(ticker, 'target')] = future_returns.rolling(window=horizon).std()
                
            else:
                raise ValueError(f"Unknown target type: {target_type}")
        
        return df
    
    def create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for machine learning models.
        
        Args:
            data: Input data with price information
            
        Returns:
            DataFrame with engineered features
        """
        df = data.copy()
        
        # For each ticker, create features
        for ticker in df.columns.get_level_values(0).unique():
            ticker_data = df[ticker]
            
            # Technical indicators
            df = self._add_technical_indicators(df, ticker, ticker_data)
            
            # Lag features
            df = self._add_lag_features(df, ticker, ticker_data)
            
            # Rolling statistics
            df = self._add_rolling_features(df, ticker, ticker_data)
            
            # Price-based features
            df = self._add_price_features(df, ticker, ticker_data)
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators for a ticker."""
        close = ticker_data['Close']
        high = ticker_data['High']
        low = ticker_data['Low']
        volume = ticker_data['Volume']
        
        # Simple Moving Averages
        for window in [5, 10, 20, 50]:
            df[(ticker, f'sma_{window}')] = close.rolling(window=window).mean()
        
        # Exponential Moving Averages
        for window in [5, 10, 20]:
            df[(ticker, f'ema_{window}')] = close.ewm(span=window).mean()
        
        # RSI
        df[(ticker, 'rsi')] = self._calculate_rsi(close)
        
        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        df[(ticker, 'macd')] = ema_12 - ema_26
        df[(ticker, 'macd_signal')] = df[(ticker, 'macd')].ewm(span=9).mean()
        
        # Bollinger Bands
        bb_window = 20
        bb_middle = close.rolling(window=bb_window).mean()
        bb_std = close.rolling(window=bb_window).std()
        df[(ticker, 'bb_upper')] = bb_middle + (bb_std * 2)
        df[(ticker, 'bb_lower')] = bb_middle - (bb_std * 2)
        df[(ticker, 'bb_position')] = (close - df[(ticker, 'bb_lower')]) / (df[(ticker, 'bb_upper')] - df[(ticker, 'bb_lower')])
        
        # ATR (Average True Range)
        df[(ticker, 'atr')] = self._calculate_atr(high, low, close)
        
        # Volume indicators
        df[(ticker, 'volume_sma')] = volume.rolling(window=20).mean()
        df[(ticker, 'volume_ratio')] = volume / df[(ticker, 'volume_sma')]
        
        return df
    
    def _add_lag_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add lag features for a ticker."""
        for lag in self.config.data.lag_features:
            # Price lags
            df[(ticker, f'close_lag_{lag}')] = ticker_data['Close'].shift(lag)
            df[(ticker, f'volume_lag_{lag}')] = ticker_data['Volume'].shift(lag)
            
            # Return lags
            returns = ticker_data['Close'].pct_change()
            df[(ticker, f'return_lag_{lag}')] = returns.shift(lag)
        
        return df
    
    def _add_rolling_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add rolling statistics for a ticker."""
        close = ticker_data['Close']
        volume = ticker_data['Volume']
        
        for window in self.config.data.rolling_windows:
            # Rolling statistics
            df[(ticker, f'close_std_{window}')] = close.rolling(window=window).std()
            df[(ticker, f'close_skew_{window}')] = close.rolling(window=window).skew()
            df[(ticker, f'close_kurt_{window}')] = close.rolling(window=window).kurt()
            
            # Rolling returns
            returns = close.pct_change()
            df[(ticker, f'return_std_{window}')] = returns.rolling(window=window).std()
            df[(ticker, f'return_mean_{window}')] = returns.rolling(window=window).mean()
            
            # Volume statistics
            df[(ticker, f'volume_std_{window}')] = volume.rolling(window=window).std()
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features for a ticker."""
        close = ticker_data['Close']
        high = ticker_data['High']
        low = ticker_data['Low']
        open_price = ticker_data['Open']
        
        # Price ratios
        df[(ticker, 'high_close_ratio')] = high / close
        df[(ticker, 'low_close_ratio')] = low / close
        df[(ticker, 'open_close_ratio')] = open_price / close
        
        # Price changes
        df[(ticker, 'daily_return')] = close.pct_change()
        df[(ticker, 'high_low_ratio')] = (high - low) / close
        
        # Volatility
        returns = close.pct_change()
        df[(ticker, 'volatility_5d')] = returns.rolling(window=5).std() * np.sqrt(252)
        df[(ticker, 'volatility_20d')] = returns.rolling(window=20).std() * np.sqrt(252)
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=window).mean()
        return atr
    
    def prepare_ml_data(self, 
                       data: pd.DataFrame,
                       target_type: str = "price_direction",
                       test_size: Optional[float] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for machine learning.
        
        Args:
            data: Input data with features
            target_type: Type of target variable
            test_size: Fraction of data to use for testing
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        test_size = test_size or self.config.model.test_size
        
        # Create target variable
        data_with_target = self.create_target_variable(data, target_type)
        
        # Prepare features and target
        X, y = self._extract_features_and_target(data_with_target)
        
        # Remove rows with NaN values
        valid_indices = ~(X.isna().any(axis=1) | y.isna())
        X = X[valid_indices]
        y = y[valid_indices]
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def _extract_features_and_target(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Extract features and target from data."""
        # Get all feature columns (exclude target)
        feature_cols = []
        target_cols = []
        
        for ticker in data.columns.get_level_values(0).unique():
            ticker_cols = data[ticker].columns
            for col in ticker_cols:
                if col == 'target':
                    target_cols.append((ticker, col))
                else:
                    feature_cols.append((ticker, col))
        
        # Extract features
        X = data[feature_cols].copy()
        X.columns = [f"{ticker}_{col}" for ticker, col in feature_cols]
        
        # Extract target (use first ticker's target)
        if target_cols:
            y = data[target_cols[0]].copy()
        else:
            raise ValueError("No target variable found")
        
        return X, y

if __name__ == "__main__":
    # Example usage
    loader = DataLoader()
    
    # Load data
    data = loader.load_data(['AAPL', 'MSFT'], '2020-01-01', '2023-12-31')
    print(f"Loaded data shape: {data.shape}")
    
    # Create features
    features = loader.create_features(data)
    print(f"Features shape: {features.shape}")
    
    # Prepare ML data
    X_train, X_test, y_train, y_test = loader.prepare_ml_data(features)
    print(f"ML data prepared: X_train {X_train.shape}, y_train {y_train.shape}")
