from .data.collector import DataCollector
from .features.engineering import AdvancedFeatureEngineer
from .models.ensemble_model import EnsembleStockPredictor
import pandas as pd

class StockAIPredictor:
    def __init__(self):
        self.collector = DataCollector()
        self.engineer = AdvancedFeatureEngineer()
        self.ensemble = EnsembleStockPredictor()

    def run_analysis(self, symbol: str):
        print(f"🚀 Starting analysis for {symbol}...")
        # 1) collect
        df = self.collector.get_historical_data(symbol, interval='1d', period='2y')
        # 2) features
        df_feat = self.engineer.add_technical_indicators(df.copy())
        df_feat = self.engineer.add_time_features(df_feat)
        df_feat = self.engineer.preprocess_features(df_feat)
        # align target
        df_lab = self.engineer.create_target_variable(df.copy())
        # keep common index
        X = df_feat.dropna().copy()
        y = df_lab.loc[X.index, 'target']
        # 3) train
        self.ensemble.train_ensemble(X, y)
        # 4) predict for the most recent row
        latest_X = X.tail(1)
        proba = self.ensemble.predict_proba_ensemble(latest_X)
        print(f"✅ Ensemble probability for 'up' class on {latest_X.index[-1].date()}: {float(proba[:, -1]):.3f}")
        return proba

def run_cli(symbol: str | None = None):
    if not symbol:
        symbol = input("Enter stock symbol (e.g., AAPL, MSFT): ").upper().strip()
    system = StockAIPredictor()
    system.run_analysis(symbol)
