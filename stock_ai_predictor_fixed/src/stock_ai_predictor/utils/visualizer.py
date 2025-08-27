import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class StockVisualizer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6B8F71']
    
    def create_interactive_dashboard(self, stock_data, predictions, probabilities, feature_importance=None):
        """Create comprehensive interactive dashboard"""
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=(
                'Price Chart with Signals', 
                'Technical Indicators',
                'Prediction Probabilities',
                'Trading Performance',
                'Feature Importance',
                'News Sentiment',
                'Volume Analysis',
                'Risk Metrics'
            ),
            specs=[
                [{"colspan": 2}, None],
                [{"colspan": 2}, None],
                [{"rowspan": 2}, {"rowspan": 2}],
                [None, None]
            ],
            vertical_spacing=0.08,
            horizontal_spacing=0.1
        )
        
        # Price chart with predictions
        fig.add_trace(go.Candlestick(
            x=stock_data.index,
            open=stock_data['open'],
            high=stock_data['high'],
            low=stock_data['low'],
            close=stock_data['close'],
            name='Price'
        ), row=1, col=1)
        
        # Add prediction signals
        buy_signals = stock_data.index[predictions == 1]
        sell_signals = stock_data.index[predictions == 0]
        
        fig.add_trace(go.Scatter(
            x=buy_signals,
            y=stock_data.loc[buy_signals, 'close'],
            mode='markers',
            marker=dict(color='green', size=12, symbol='triangle-up', line=dict(width=2, color='darkgreen')),
            name='Buy Signal',
            hovertemplate='Buy<extra></extra>'
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=sell_signals,
            y=stock_data.loc[sell_signals, 'close'],
            mode='markers',
            marker=dict(color='red', size=12, symbol='triangle-down', line=dict(width=2, color='darkred')),
            name='Sell Signal',
            hovertemplate='Sell<extra></extra>'
        ), row=1, col=1)
        
        # Technical indicators
        if 'rsi_14' in stock_data.columns:
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['rsi_14'],
                name='RSI',
                line=dict(color='blue')
            ), row=2, col=1)
            
            # Add RSI bands
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # Prediction probabilities
        if probabilities is not None:
            fig.add_trace(go.Scatter(
                x=stock_data.index[-len(probabilities):],
                y=probabilities[:, 1],  # Probability of up movement
                name='Up Probability',
                line=dict(color='green'),
                fill='tozeroy'
            ), row=3, col=1)
            
            fig.add_trace(go.Scatter(
                x=stock_data.index[-len(probabilities):],
                y=probabilities[:, 0],  # Probability of down movement
                name='Down Probability',
                line=dict(color='red'),
                fill='tozeroy'
            ), row=3, col=1)
        
        # Feature importance
        if feature_importance is not None:
            top_features = feature_importance.head(10)
            fig.add_trace(go.Bar(
                x=top_features['mean'],
                y=top_features.index,
                orientation='h',
                name='Feature Importance',
                marker_color='orange'
            ), row=3, col=2)
        
        # Volume analysis
        if 'volume' in stock_data.columns:
            fig.add_trace(go.Bar(
                x=stock_data.index,
                y=stock_data['volume'],
                name='Volume',
                marker_color='rgba(100, 100, 100, 0.6)'
            ), row=4, col=1)
        
        # Update layout
        fig.update_layout(
            height=1200,
            title_text="Advanced Stock Analysis Dashboard",
            showlegend=True,
            template="plotly_white"
        )
        
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="Probability", row=3, col=1)
        fig.update_yaxes(title_text="Importance", row=3, col=2)
        fig.update_yaxes(title_text="Volume", row=4, col=1)
        
        return fig
    
    def plot_model_performance(self, history):
        """Plot training history for deep learning models"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        # Precision
        if 'precision' in history.history:
            ax3.plot(history.history['precision'], label='Training Precision')
            ax3.plot(history.history['val_precision'], label='Validation Precision')
            ax3.set_title('Model Precision')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Precision')
            ax3.legend()
        
        # Recall
        if 'recall' in history.history:
            ax4.plot(history.history['recall'], label='Training Recall')
            ax4.plot(history.history['val_recall'], label='Validation Recall')
            ax4.set_title('Model Recall')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Recall')
            ax4.legend()
        
        plt.tight_layout()
        return fig