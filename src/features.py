"""
Feature engineering module for ML Market Predictor.

This module provides comprehensive feature engineering capabilities
for financial time series data, including technical indicators,
statistical features, and domain-specific transformations.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

from .config import get_config

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Advanced feature engineering for financial time series data.
    """
    
    def __init__(self, config=None):
        """
        Initialize feature engineer.
        
        Args:
            config: Configuration object (optional)
        """
        self.config = config or get_config()
        self.scalers = {}
        self.feature_importance = {}
        
    def create_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive feature set for financial data.
        
        Args:
            data: Input data with OHLCV information
            
        Returns:
            DataFrame with engineered features
        """
        df = data.copy()
        
        # For each ticker, create features
        for ticker in df.columns.get_level_values(0).unique():
            ticker_data = df[ticker]
            
            # Technical indicators
            df = self._add_technical_indicators(df, ticker, ticker_data)
            
            # Statistical features
            df = self._add_statistical_features(df, ticker, ticker_data)
            
            # Time-based features
            df = self._add_time_features(df, ticker, ticker_data)
            
            # Market microstructure features
            df = self._add_microstructure_features(df, ticker, ticker_data)
            
            # Cross-asset features (if multiple tickers)
            if len(df.columns.get_level_values(0).unique()) > 1:
                df = self._add_cross_asset_features(df, ticker, ticker_data)
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add comprehensive technical indicators."""
        close = ticker_data['Close']
        high = ticker_data['High']
        low = ticker_data['Low']
        volume = ticker_data['Volume']
        
        # Moving Averages
        for window in [5, 10, 20, 50, 100]:
            df[(ticker, f'sma_{window}')] = close.rolling(window=window).mean()
            df[(ticker, f'ema_{window}')] = close.ewm(span=window).mean()
        
        # Price relative to moving averages
        for window in [20, 50]:
            sma = close.rolling(window=window).mean()
            df[(ticker, f'price_sma_ratio_{window}')] = close / sma
            df[(ticker, f'price_sma_diff_{window}')] = (close - sma) / sma
        
        # RSI with multiple timeframes
        for window in [14, 21, 30]:
            df[(ticker, f'rsi_{window}')] = self._calculate_rsi(close, window)
        
        # MACD variations
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        df[(ticker, 'macd')] = ema_12 - ema_26
        df[(ticker, 'macd_signal')] = df[(ticker, 'macd')].ewm(span=9).mean()
        df[(ticker, 'macd_histogram')] = df[(ticker, 'macd')] - df[(ticker, 'macd_signal')]
        
        # Bollinger Bands with multiple standard deviations
        for window in [20, 30]:
            for std in [1, 2, 3]:
                bb_middle = close.rolling(window=window).mean()
                bb_std = close.rolling(window=window).std()
                df[(ticker, f'bb_upper_{window}_{std}')] = bb_middle + (bb_std * std)
                df[(ticker, f'bb_lower_{window}_{std}')] = bb_middle - (bb_std * std)
                df[(ticker, f'bb_position_{window}_{std}')] = (close - df[(ticker, f'bb_lower_{window}_{std}')]) / (df[(ticker, f'bb_upper_{window}_{std}')] - df[(ticker, f'bb_lower_{window}_{std}')])
        
        # Stochastic Oscillator
        df[(ticker, 'stoch_k')], df[(ticker, 'stoch_d')] = self._calculate_stochastic(high, low, close)
        
        # Williams %R
        df[(ticker, 'williams_r')] = self._calculate_williams_r(high, low, close)
        
        # Commodity Channel Index (CCI)
        df[(ticker, 'cci')] = self._calculate_cci(high, low, close)
        
        # Average True Range
        df[(ticker, 'atr')] = self._calculate_atr(high, low, close)
        
        # Volume indicators
        df[(ticker, 'volume_sma')] = volume.rolling(window=20).mean()
        df[(ticker, 'volume_ratio')] = volume / df[(ticker, 'volume_sma')]
        df[(ticker, 'volume_price_trend')] = self._calculate_vpt(close, volume)
        
        # On-Balance Volume
        df[(ticker, 'obv')] = self._calculate_obv(close, volume)
        
        return df
    
    def _add_statistical_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add statistical features."""
        close = ticker_data['Close']
        volume = ticker_data['Volume']
        
        # Rolling statistics
        for window in [5, 10, 20, 50]:
            # Price statistics
            df[(ticker, f'close_std_{window}')] = close.rolling(window=window).std()
            df[(ticker, f'close_skew_{window}')] = close.rolling(window=window).skew()
            df[(ticker, f'close_kurt_{window}')] = close.rolling(window=window).kurt()
            df[(ticker, f'close_min_{window}')] = close.rolling(window=window).min()
            df[(ticker, f'close_max_{window}')] = close.rolling(window=window).max()
            
            # Return statistics
            returns = close.pct_change()
            df[(ticker, f'return_std_{window}')] = returns.rolling(window=window).std()
            df[(ticker, f'return_skew_{window}')] = returns.rolling(window=window).skew()
            df[(ticker, f'return_kurt_{window}')] = returns.rolling(window=window).kurt()
            df[(ticker, f'return_mean_{window}')] = returns.rolling(window=window).mean()
            
            # Volume statistics
            df[(ticker, f'volume_std_{window}')] = volume.rolling(window=window).std()
            df[(ticker, f'volume_skew_{window}')] = volume.rolling(window=window).skew()
        
        # Lag features
        for lag in [1, 2, 3, 5, 10, 20]:
            df[(ticker, f'close_lag_{lag}')] = close.shift(lag)
            df[(ticker, f'volume_lag_{lag}')] = volume.shift(lag)
            df[(ticker, f'return_lag_{lag}')] = returns.shift(lag)
        
        # Autocorrelation features
        for lag in [1, 5, 10, 20]:
            df[(ticker, f'return_autocorr_{lag}')] = returns.rolling(window=50).apply(lambda x: x.autocorr(lag=lag))
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        # Day of week
        df[(ticker, 'day_of_week')] = df.index.dayofweek
        df[(ticker, 'is_monday')] = (df.index.dayofweek == 0).astype(int)
        df[(ticker, 'is_friday')] = (df.index.dayofweek == 4).astype(int)
        
        # Month
        df[(ticker, 'month')] = df.index.month
        df[(ticker, 'quarter')] = df.index.quarter
        
        # Year
        df[(ticker, 'year')] = df.index.year
        
        # Cyclical encoding for time features
        df[(ticker, 'day_of_week_sin')] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df[(ticker, 'day_of_week_cos')] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        df[(ticker, 'month_sin')] = np.sin(2 * np.pi * df.index.month / 12)
        df[(ticker, 'month_cos')] = np.cos(2 * np.pi * df.index.month / 12)
        
        return df
    
    def _add_microstructure_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add market microstructure features."""
        close = ticker_data['Close']
        high = ticker_data['High']
        low = ticker_data['Low']
        volume = ticker_data['Volume']
        
        # Price impact features
        df[(ticker, 'high_low_ratio')] = (high - low) / close
        df[(ticker, 'open_close_ratio')] = ticker_data['Open'] / close
        
        # Volatility measures
        returns = close.pct_change()
        df[(ticker, 'realized_volatility_5d')] = returns.rolling(window=5).std() * np.sqrt(252)
        df[(ticker, 'realized_volatility_20d')] = returns.rolling(window=20).std() * np.sqrt(252)
        
        # Garman-Klass volatility
        df[(ticker, 'gk_volatility')] = self._calculate_gk_volatility(high, low, close)
        
        # Parkinson volatility
        df[(ticker, 'parkinson_volatility')] = self._calculate_parkinson_volatility(high, low)
        
        # Volume-weighted features
        df[(ticker, 'vwap')] = self._calculate_vwap(high, low, close, volume)
        df[(ticker, 'price_vwap_ratio')] = close / df[(ticker, 'vwap')]
        
        # Bid-ask spread proxy
        df[(ticker, 'spread_proxy')] = (high - low) / close
        
        return df
    
    def _add_cross_asset_features(self, df: pd.DataFrame, ticker: str, ticker_data: pd.DataFrame) -> pd.DataFrame:
        """Add cross-asset features."""
        close = ticker_data['Close']
        
        # Get other tickers
        other_tickers = [t for t in df.columns.get_level_values(0).unique() if t != ticker]
        
        for other_ticker in other_tickers:
            if other_ticker in df.columns.get_level_values(0):
                other_close = df[other_ticker]['Close']
                
                # Price ratio
                df[(ticker, f'price_ratio_{other_ticker}')] = close / other_close
                
                # Correlation
                df[(ticker, f'correlation_{other_ticker}')] = close.rolling(window=20).corr(other_close)
                
                # Relative strength
                df[(ticker, f'relative_strength_{other_ticker}')] = close.pct_change() - other_close.pct_change()
        
        return df
    
    def select_features(self, 
                       X: pd.DataFrame, 
                       y: pd.Series, 
                       method: str = "mutual_info",
                       k: int = 50) -> pd.DataFrame:
        """
        Select most important features.
        
        Args:
            X: Feature matrix
            y: Target variable
            method: Feature selection method ('mutual_info', 'f_regression', 'variance')
            k: Number of features to select
            
        Returns:
            DataFrame with selected features
        """
        if method == "mutual_info":
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
        elif method == "f_regression":
            selector = SelectKBest(score_func=f_regression, k=k)
        elif method == "variance":
            from sklearn.feature_selection import VarianceThreshold
            selector = VarianceThreshold(threshold=0.01)
        else:
            raise ValueError(f"Unknown selection method: {method}")
        
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()]
        
        self.feature_importance = dict(zip(selected_features, selector.scores_))
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    def scale_features(self, 
                      X_train: pd.DataFrame, 
                      X_test: pd.DataFrame, 
                      method: str = "standard") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Scale features for machine learning.
        
        Args:
            X_train: Training features
            X_test: Test features
            method: Scaling method ('standard', 'minmax', 'robust')
            
        Returns:
            Tuple of scaled training and test features
        """
        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        elif method == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        # Fit on training data
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        # Transform test data
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        # Store scaler for later use
        self.scalers[method] = scaler
        
        return X_train_scaled, X_test_scaled
    
    # Technical indicator calculation methods
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series, k_window: int = 14, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Calculate Stochastic Oscillator."""
        lowest_low = low.rolling(window=k_window).min()
        highest_high = high.rolling(window=k_window).max()
        k_percent = 100 * (close - lowest_low) / (highest_high - lowest_low)
        d_percent = k_percent.rolling(window=d_window).mean()
        return k_percent, d_percent
    
    def _calculate_williams_r(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Williams %R."""
        highest_high = high.rolling(window=window).max()
        lowest_low = low.rolling(window=window).min()
        williams_r = -100 * (highest_high - close) / (highest_high - lowest_low)
        return williams_r
    
    def _calculate_cci(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20) -> pd.Series:
        """Calculate Commodity Channel Index."""
        typical_price = (high + low + close) / 3
        sma_tp = typical_price.rolling(window=window).mean()
        mad = typical_price.rolling(window=window).apply(lambda x: np.mean(np.abs(x - x.mean())))
        cci = (typical_price - sma_tp) / (0.015 * mad)
        return cci
    
    def _calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=window).mean()
        return atr
    
    def _calculate_vpt(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Calculate Volume Price Trend."""
        price_change = close.pct_change()
        vpt = (volume * price_change).cumsum()
        return vpt
    
    def _calculate_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Calculate On-Balance Volume."""
        price_change = close.diff()
        obv = np.where(price_change > 0, volume, np.where(price_change < 0, -volume, 0)).cumsum()
        return pd.Series(obv, index=close.index)
    
    def _calculate_gk_volatility(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Calculate Garman-Klass volatility."""
        log_hl = np.log(high / low)
        log_co = np.log(close / close.shift(1))
        gk = 0.5 * log_hl**2 - (2*np.log(2) - 1) * log_co**2
        return gk.rolling(window=20).mean()
    
    def _calculate_parkinson_volatility(self, high: pd.Series, low: pd.Series) -> pd.Series:
        """Calculate Parkinson volatility."""
        log_hl = np.log(high / low)
        parkinson = (1 / (4 * np.log(2))) * log_hl**2
        return parkinson.rolling(window=20).mean()
    
    def _calculate_vwap(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Calculate Volume Weighted Average Price."""
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).rolling(window=20).sum() / volume.rolling(window=20).sum()
        return vwap

if __name__ == "__main__":
    # Example usage
    engineer = FeatureEngineer()
    
    # Create sample data
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    np.random.seed(42)
    
    # Sample OHLCV data
    data = pd.DataFrame({
        'Open': 100 + np.cumsum(np.random.randn(len(dates)) * 0.01),
        'High': 100 + np.cumsum(np.random.randn(len(dates)) * 0.01) + np.random.rand(len(dates)) * 2,
        'Low': 100 + np.cumsum(np.random.randn(len(dates)) * 0.01) - np.random.rand(len(dates)) * 2,
        'Close': 100 + np.cumsum(np.random.randn(len(dates)) * 0.01),
        'Volume': np.random.randint(1000, 10000, len(dates))
    }, index=dates)
    
    # Create multi-level columns
    data.columns = pd.MultiIndex.from_product([['AAPL'], data.columns], names=['Ticker', 'Price'])
    
    # Engineer features
    features = engineer.create_all_features(data)
    print(f"Created {features.shape[1]} features")
    print(f"Feature columns: {list(features.columns.get_level_values(1))[:10]}...")
