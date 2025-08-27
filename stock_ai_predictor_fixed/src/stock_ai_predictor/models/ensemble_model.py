from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import joblib
from ..config.settings import config

import pandas as pd


class EnsembleStockPredictor:
    def __init__(self):
        self.models = {
            'xgb': XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            ),
            'lgbm': LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            ),
            'catboost': CatBoostClassifier(
                iterations=200,
                learning_rate=0.05,
                depth=6,
                subsample=0.8,
                random_state=42,
                verbose=0
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'mlp': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                early_stopping=True,
                random_state=42,
                max_iter=1000
            )
        }
        
        self.ensemble = VotingClassifier(
            estimators=[(name, model) for name, model in self.models.items()],
            voting='soft',
            n_jobs=-1
        )
        
        self.feature_importance = None
    
    def train_ensemble(self, X, y):
        """Train ensemble model with time-series cross-validation"""
        tscv = TimeSeriesSplit(n_splits=5)
        
        print("Training ensemble model with cross-validation...")
        
        # Individual model performance
        model_scores = {}
        for name, model in self.models.items():
            cv_scores = cross_val_score(model, X, y, cv=tscv, 
                                      scoring='accuracy', n_jobs=-1)
            model_scores[name] = {
                'mean_accuracy': cv_scores.mean(),
                'std_accuracy': cv_scores.std()
            }
            print(f"{name}: {cv_scores.mean():.3f} ± {cv_scores.std() * 2:.3f}")
        
        # Ensemble performance
        ensemble_scores = cross_val_score(self.ensemble, X, y, cv=tscv,
                                        scoring='accuracy', n_jobs=-1)
        model_scores['ensemble'] = {
            'mean_accuracy': ensemble_scores.mean(),
            'std_accuracy': ensemble_scores.std()
        }
        print(f"Ensemble: {ensemble_scores.mean():.3f} ± {ensemble_scores.std() * 2:.3f}")
        
        # Train final ensemble
        self.ensemble.fit(X, y)
        
        # Feature importance from tree-based models
        self._calculate_feature_importance(X)
        
        return model_scores
    
    def _calculate_feature_importance(self, X):
        """Calculate feature importance from ensemble models"""
        importance_dict = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_dict[name] = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # For linear models, take absolute coefficients
                importance_dict[name] = np.abs(model.coef_[0])
        
        if importance_dict:
            self.feature_importance = pd.DataFrame(importance_dict, index=X.columns)
            self.feature_importance['mean'] = self.feature_importance.mean(axis=1)
            self.feature_importance = self.feature_importance.sort_values('mean', ascending=False)
    
    def predict_proba_ensemble(self, X):
        """Get probability predictions from all models"""
        predictions = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                predictions[name] = model.predict_proba(X)
        
        predictions['ensemble'] = self.ensemble.predict_proba(X)
        
        return predictions
    
    def save_models(self, filepath):
        """Save trained models"""
        joblib.dump({
            'ensemble': self.ensemble,
            'models': self.models,
            'feature_importance': self.feature_importance
        }, filepath)
    
    def load_models(self, filepath):
        """Load trained models"""
        saved_data = joblib.load(filepath)
        self.ensemble = saved_data['ensemble']
        self.models = saved_data['models']
        self.feature_importance = saved_data['feature_importance']