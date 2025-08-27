import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, PowerTransformer, StandardScaler
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from ..utils.ta_compat import talib
from ..config.settings import config

class DataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.imputer = KNNImputer(n_neighbors=5)
        self.power_transformer = PowerTransformer()
        self.feature_selector = None
        self.feature_names = None
        
    def handle_missing_values(self, df, strategy='knn'):
        """Handle missing values in dataframe"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if strategy == 'knn':
            imputer = KNNImputer(n_neighbors=5)
        else:
            imputer = SimpleImputer(strategy=strategy)
        
        df_imputed = df.copy()
        df_imputed[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        return df_imputed
    
    def detect_and_handle_outliers(self, df, method='IQR'):
        """Detect and handle outliers"""
        df_clean = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if method == 'IQR':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap outliers
                df_clean[col] = np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col])
                df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound, df_clean[col])
            
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df_clean[col] = np.where(z_scores > 3, df[col].median(), df_clean[col])
        
        return df_clean
    
    def scale_features(self, df, method='robust'):
        """Scale features using specified method"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == 'robust':
            scaler = RobustScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        elif method == 'power':
            scaler = PowerTransformer()
        else:
            raise ValueError("Invalid scaling method")
        
        scaled_data = scaler.fit_transform(df[numeric_cols])
        df_scaled = df.copy()
        df_scaled[numeric_cols] = scaled_data
        
        # Store scaler for inverse transformation
        self.scalers[method] = scaler
        
        return df_scaled
    
    def create_lagged_features(self, df, columns, lags=[1, 2, 3, 5, 10]):
        """Create lagged features for time series"""
        df_lagged = df.copy()
        
        for col in columns:
            for lag in lags:
                df_lagged[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df_lagged
    
    def create_rolling_features(self, df, columns, windows=[5, 10, 20, 50]):
        """Create rolling statistics features"""
        df_rolling = df.copy()
        
        for col in columns:
            for window in windows:
                df_rolling[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window).mean()
                df_rolling[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window).std()
                df_rolling[f'{col}_rolling_min_{window}'] = df[col].rolling(window=window).min()
                df_rolling[f'{col}_rolling_max_{window}'] = df[col].rolling(window=window).max()
        
        return df_rolling
    
    def create_technical_indicators(self, df):
        """Create technical indicators using TA-Lib"""
        df_tech = df.copy()
        
        # RSI
        df_tech['rsi_14'] = talib.RSI(df['close'], timeperiod=14)
        df_tech['rsi_21'] = talib.RSI(df['close'], timeperiod=21)
        
        # MACD
        macd, macd_signal, macd_hist = talib.MACD(df['close'])
        df_tech['macd'] = macd
        df_tech['macd_signal'] = macd_signal
        df_tech['macd_hist'] = macd_hist
        
        # Bollinger Bands
        df_tech['bb_upper'], df_tech['bb_middle'], df_tech['bb_lower'] = talib.BBANDS(
            df['close'], timeperiod=20)
        
        # Stochastic
        df_tech['stoch_k'], df_tech['stoch_d'] = talib.STOCH(
            df['high'], df['low'], df['close'])
        
        # ATR
        df_tech['atr_14'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
        
        return df_tech
    
    def select_features(self, X, y, k=20, method='mutual_info'):
        """Select top k features using statistical tests"""
        if method == 'mutual_info':
            selector = SelectKBest(mutual_info_classif, k=k)
        else:
            selector = SelectKBest(f_classif, k=k)
        
        X_selected = selector.fit_transform(X, y)
        self.feature_selector = selector
        self.feature_names = X.columns[selector.get_support()]
        
        return pd.DataFrame(X_selected, columns=self.feature_names, index=X.index)
    
    def preprocess_pipeline(self, df, target_column=None):
        """Complete preprocessing pipeline"""
        print("Starting data preprocessing pipeline...")
        
        # Step 1: Handle missing values
        print("Handling missing values...")
        df_clean = self.handle_missing_values(df)
        
        # Step 2: Handle outliers
        print("Handling outliers...")
        df_clean = self.detect_and_handle_outliers(df_clean)
        
        # Step 3: Create technical features
        print("Creating technical indicators...")
        df_tech = self.create_technical_indicators(df_clean)
        
        # Step 4: Create lagged features
        print("Creating lagged features...")
        numeric_cols = df_tech.select_dtypes(include=[np.number]).columns
        df_lagged = self.create_lagged_features(df_tech, numeric_cols)
        
        # Step 5: Create rolling features
        print("Creating rolling features...")
        df_rolling = self.create_rolling_features(df_lagged, numeric_cols)
        
        # Step 6: Scale features
        print("Scaling features...")
        df_scaled = self.scale_features(df_rolling)
        
        # Step 7: Feature selection (if target provided)
        if target_column is not None and target_column in df_scaled.columns:
            print("Selecting features...")
            X = df_scaled.drop(columns=[target_column])
            y = df_scaled[target_column]
            df_final = self.select_features(X, y)
            df_final[target_column] = y
        else:
            df_final = df_scaled
        
        print("Preprocessing pipeline completed!")
        return df_final
    
    def inverse_transform(self, df_scaled, method='robust'):
        """Inverse transform scaled data"""
        if method not in self.scalers:
            raise ValueError("Scaler not found")
        
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
        df_original = df_scaled.copy()
        df_original[numeric_cols] = self.scalers[method].inverse_transform(df_scaled[numeric_cols])
        
        return df_original