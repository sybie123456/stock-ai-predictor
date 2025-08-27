import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent.parent
        self.config_path = self.base_dir / "config.yaml"
        self.load_config()
    
    def load_config(self):
        with open(self.config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Override with environment variables
        self.config['api_keys']['alpha_vantage'] = os.getenv('ALPHA_VANTAGE_KEY', 
                                                           self.config['api_keys']['alpha_vantage'])
        self.config['api_keys']['newsapi'] = os.getenv('NEWSAPI_KEY', 
                                                     self.config['api_keys']['newsapi'])
        self.config['api_keys']['finnhub'] = os.getenv('FINNHUB_KEY', 
                                                     self.config['api_keys']['finnhub'])
    
    def get(self, key, default=None):
        keys = key.split('.')
        value = self.config
        for k in keys:
            value = value.get(k, {})
            if value == {}:
                return default
        return value

config = Config()