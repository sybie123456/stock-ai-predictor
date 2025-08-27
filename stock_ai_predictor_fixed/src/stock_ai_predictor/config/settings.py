import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

class Config:
    def __init__(self):
        # Bepaal base directory - ga twee niveaus omhoog vanaf settings.py
        self.base_dir = Path(__file__).resolve().parent.parent.parent
        self.config_path = self.base_dir / "config" / "config.yaml"
        self.env_path = self.base_dir / "config" / ".env"
        
        print(f"Base directory: {self.base_dir}")
        print(f"Config path: {self.config_path}")
        print(f"Env path: {self.env_path}")
        
        # Load environment variables
        self.load_environment_vars()
        
        # Load config
        self.load_config()
    
    def load_environment_vars(self):
        """Load environment variables from .env file"""
        if self.env_path.exists():
            load_dotenv(dotenv_path=self.env_path)
            print("✅ Loaded .env file from config directory")
        else:
            # Fallback to root .env
            root_env = self.base_dir / ".env"
            if root_env.exists():
                load_dotenv(dotenv_path=root_env)
                print("✅ Loaded .env file from root directory")
            else:
                print("⚠️  No .env file found. Using default values.")
    
    def load_config(self):
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            self.create_default_config()
        
        try:
            with open(self.config_path, 'r') as file:
                self.config = yaml.safe_load(file) or {}
            print("✅ Loaded config.yaml")
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            self.config = {}
            self.create_default_config()
    
    def create_default_config(self):
        """Create default config file if it doesn't exist"""
        default_config = {
            'api_keys': {
                'alpha_vantage': os.getenv('ALPHA_VANTAGE_KEY', 'YOUR_ALPHA_VANTAGE_KEY'),
                'newsapi': os.getenv('NEWSAPI_KEY', 'YOUR_NEWSAPI_KEY'),
                'finnhub': os.getenv('FINNHUB_KEY', 'YOUR_FINNHUB_KEY')
            },
            'data_settings': {
                'lookback_days': 30,
                'forecast_days': 1,
                'test_size': 0.2,
                'validation_size': 0.1
            },
            'model_settings': {
                'ensemble_models': ['xgboost', 'lightgbm', 'catboost', 'random_forest'],
                'lstm_units': [64, 32],
                'dropout_rate': 0.2,
                'learning_rate': 0.001,
                'batch_size': 32,
                'epochs': 100
            },
            'trading_settings': {
                'initial_capital': 10000,
                'transaction_cost': 0.001,
                'stop_loss': 0.05,
                'take_profit': 0.08
            },
            'feature_settings': {
                'technical_indicators': ['rsi', 'macd', 'bollinger_bands', 'stoch', 'atr', 'obv', 'adx'],
                'statistical_features': ['returns', 'volatility', 'momentum', 'mean_reversion', 'skewness', 'kurtosis']
            },
            'streaming_settings': {
                'symbols': ['AAPL', 'MSFT', 'GOOGL', 'AMZN'],
                'update_interval': 60
            }
        }
        
        # Create config directory if it doesn't exist
        self.config_path.parent.mkdir(exist_ok=True)
        
        try:
            with open(self.config_path, 'w') as file:
                yaml.dump(default_config, file, default_flow_style=False)
            print(f"✅ Created default config file at: {self.config_path}")
        except Exception as e:
            print(f"❌ Error creating default config: {e}")
        
        self.config = default_config
    
    def get(self, key, default=None):
        """Get config value using dot notation"""
        try:
            keys = key.split('.')
            value = self.config
            for k in keys:
                value = value.get(k, {})
            return value if value != {} else default
        except (AttributeError, KeyError):
            return default

# Create global config instance
config = Config()