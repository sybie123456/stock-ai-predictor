import pandas as pd
import numpy as np
from ..utils.ta_compat import talib
from ta import add_all_ta_features
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import RobustScaler, PowerTransformer
from sklearn.impute import KNNImputer
from ..config.settings import config

class AdvancedFeatureEngineer:
    def __init__(self):
        self.scaler = RobustScaler()
        self.imputer = KNNImputer(n_neighbors=5)
        self.power_transformer = PowerTransformer()
    
    def add_technical_indicators(self, df):
        """Add comprehensive technical indicators"""
        df = df.copy()
        
        # Price-based features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['price_change'] = df['close'].diff()
        
        # RSI
        df['rsi_14'] = RSIIndicator(df['close'], window=14).rsi()
        df['rsi_21'] = RSIIndicator(df['close'], window=21).rsi()
        
        # MACD
        macd = MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_hist'] = macd.macd_diff()
        
        # Bollinger Bands
        bb = BollingerBands(df['close'])
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_middle'] = bb.bollinger_mavg()
        df['bb_lower'] = bb.bollinger_lband()
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # Stochastic
        stoch = StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # ATR
        df['atr_14'] = AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        
        # ADX
        df['adx_14'] = ADXIndicator(df['high'], df['low'], df['close']).adx()
        
        # OBV
        df['obv'] = OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
        
        # Volume features
        df['volume_ma_5'] = df['volume'].rolling(5).mean()
        df['volume_ma_21'] = df['volume'].rolling(21).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma_21']
        
        # Price momentum
        df['momentum_5'] = df['close'] / df['close'].shift(5) - 1
        df['momentum_21'] = df['close'] / df['close'].shift(21) - 1
        
        # Volatility
        df['volatility_5'] = df['returns'].rolling(5).std()
        df['volatility_21'] = df['returns'].rolling(21).std()
        
        # Mean reversion
        df['mean_reversion_5'] = (df['close'] - df['close'].rolling(5).mean()) / df['close'].rolling(5).std()
        df['mean_reversion_21'] = (df['close'] - df['close'].rolling(21).mean()) / df['close'].rolling(21).std()
        
        # Statistical features
        df['returns_skew_21'] = df['returns'].rolling(21).skew()
        df['returns_kurt_21'] = df['returns'].rolling(21).kurt()
        
        return df
    
    def add_time_features(self, df):
        """Add time-based features"""
        df = df.copy()
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        df['year'] = df.index.year
        df['is_month_start'] = df.index.is_month_start.astype(int)
        df['is_month_end'] = df.index.is_month_end.astype(int)
        
        return df
    
    def create_target_variable(self, df, forecast_days=1, threshold=0.01):
        """Create target variable for prediction"""
        df = df.copy()
        # Future price change
        df['future_return'] = df['close'].shift(-forecast_days) / df['close'] - 1
        
        # Binary classification target
        df['target'] = np.where(df['future_return'] > threshold, 1, 0)
        
        # Multi-class target (for more granular predictions)
        conditions = [
            df['future_return'] < -threshold,
            (df['future_return'] >= -threshold) & (df['future_return'] <= threshold),
            df['future_return'] > threshold
        ]
        choices = [0, 1, 2]  # 0: down, 1: neutral, 2: up
        df['target_multi'] = np.select(conditions, choices, default=1)
        
        return df
    
    def preprocess_features(self, df):
        """Preprocess features for modeling"""
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_numeric = df[numeric_cols].copy()
        
        # Impute missing values
        df_imputed = pd.DataFrame(
            self.imputer.fit_transform(df_numeric),
            columns=df_numeric.columns,
            index=df_numeric.index
        )
        
        # Scale features
        df_scaled = pd.DataFrame(
            self.scaler.fit_transform(df_imputed),
            columns=df_imputed.columns,
            index=df_imputed.index
        )
        
        # Power transform
        df_transformed = pd.DataFrame(
            self.power_transformer.fit_transform(df_scaled),
            columns=df_scaled.columns,
            index=df_scaled.index
        )
        
        return df_transformed