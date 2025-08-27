import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from ..config.settings import config

class PortfolioBacktester:
    def __init__(self):
        self.initial_capital = config.get('trading_settings.initial_capital', 10000)
        self.transaction_cost = config.get('trading_settings.transaction_cost', 0.001)
        self.stop_loss = config.get('trading_settings.stop_loss', 0.05)
        self.take_profit = config.get('trading_settings.take_profit', 0.08)
        
    def backtest_strategy(self, predictions, prices, probabilities, confidence_threshold=0.6):
        """Backtest trading strategy with risk management"""
        if len(predictions) != len(prices):
            raise ValueError("Predictions and prices must have same length")
        
        capital = self.initial_capital
        position = 0
        entry_price = 0
        trades = []
        equity_curve = []
        
        for i in range(len(predictions)):
            current_price = prices.iloc[i] if isinstance(prices, pd.Series) else prices[i]
            current_prob = probabilities[i] if probabilities is not None else [0.5, 0.5]
            
            # Check stop loss and take profit for existing position
            if position > 0:
                price_change = (current_price - entry_price) / entry_price
                
                # Stop loss trigger
                if price_change <= -self.stop_loss:
                    capital = position * current_price * (1 - self.transaction_cost)
                    trades.append(('SELL', 'STOP_LOSS', current_price, capital))
                    position = 0
                
                # Take profit trigger
                elif price_change >= self.take_profit:
                    capital = position * current_price * (1 - self.transaction_cost)
                    trades.append(('SELL', 'TAKE_PROFIT', current_price, capital))
                    position = 0
            
            # Execute new trades based on predictions
            if position == 0:
                # Buy signal with high confidence
                if predictions[i] == 1 and current_prob[1] > confidence_threshold:
                    position = capital / current_price
                    entry_price = current_price
                    capital = 0
                    trades.append(('BUY', 'SIGNAL', current_price, position))
            
            elif position > 0:
                # Sell signal with high confidence
                if predictions[i] == 0 and current_prob[0] > confidence_threshold:
                    capital = position * current_price * (1 - self.transaction_cost)
                    trades.append(('SELL', 'SIGNAL', current_price, capital))
                    position = 0
            
            # Track equity curve
            current_equity = capital + (position * current_price if position > 0 else 0)
            equity_curve.append(current_equity)
        
        # Close final position if any
        if position > 0:
            final_price = prices.iloc[-1] if isinstance(prices, pd.Series) else prices[-1]
            capital = position * final_price * (1 - self.transaction_cost)
            trades.append(('SELL', 'CLOSE', final_price, capital))
        
        # Calculate performance metrics
        equity_series = pd.Series(equity_curve)
        returns = equity_series.pct_change().fillna(0)
        
        performance = {
            'final_capital': capital,
            'total_return': (capital / self.initial_capital - 1) * 100,
            'sharpe_ratio': self.calculate_sharpe_ratio(returns),
            'max_drawdown': self.calculate_max_drawdown(equity_series),
            'num_trades': len(trades),
            'win_rate': self.calculate_win_rate(trades),
            'profit_factor': self.calculate_profit_factor(trades)
        }
        
        return trades, performance, equity_series
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.02):
        """Calculate annualized Sharpe ratio"""
        excess_returns = returns - (risk_free_rate / 252)
        if len(excess_returns) == 0 or excess_returns.std() == 0:
            return 0
        return (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
    
    def calculate_max_drawdown(self, equity_curve):
        """Calculate maximum drawdown"""
        peak = equity_curve.expanding(min_periods=1).max()
        drawdown = (equity_curve - peak) / peak
        return drawdown.min() * 100  # Return as percentage
    
    def calculate_win_rate(self, trades):
        """Calculate win rate of trades"""
        if len(trades) < 2:
            return 0
        
        wins = 0
        for i in range(0, len(trades)-1, 2):
            if trades[i][0] == 'BUY' and trades[i+1][0] == 'SELL':
                buy_price = trades[i][2]
                sell_price = trades[i+1][2]
                if sell_price > buy_price:
                    wins += 1
        
        return wins / (len(trades) // 2) * 100 if len(trades) >= 2 else 0
    
    def calculate_profit_factor(self, trades):
        """Calculate profit factor"""
        gross_profit = 0
        gross_loss = 0
        
        for i in range(0, len(trades)-1, 2):
            if trades[i][0] == 'BUY' and trades[i+1][0] == 'SELL':
                buy_price = trades[i][2]
                sell_price = trades[i+1][2]
                pnl = (sell_price - buy_price) / buy_price
                
                if pnl > 0:
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)
        
        if gross_loss == 0:
            return float('inf')
        return gross_profit / gross_loss
    
    def generate_trade_report(self, trades):
        """Generate detailed trade report"""
        report = []
        for i in range(0, len(trades)-1, 2):
            if trades[i][0] == 'BUY' and trades[i+1][0] == 'SELL':
                buy_trade = trades[i]
                sell_trade = trades[i+1]
                
                pnl = (sell_trade[2] - buy_trade[2]) / buy_trade[2] * 100
                duration = "N/A"  # Could add timestamps if available
                
                report.append({
                    'entry_price': buy_trade[2],
                    'exit_price': sell_trade[2],
                    'pnl_percent': pnl,
                    'duration': duration,
                    'entry_reason': buy_trade[1],
                    'exit_reason': sell_trade[1]
                })
        
        return pd.DataFrame(report)