import pandas as pd
import numpy as np
from datetime import datetime
import time
from threading import Thread
from ..config.settings import config

class RealTimeMonitor:
    def __init__(self):
        self.performance_metrics = {}
        self.prediction_history = []
        self.actual_movements = []
        self.start_time = datetime.now()
        
    def track_performance(self, predictions, actual_movements, probabilities=None):
        """Track model performance in real-time"""
        if len(predictions) != len(actual_movements):
            raise ValueError("Predictions and actual movements must have same length")
        
        accuracy = np.mean(predictions == actual_movements)
        
        # Precision, Recall, F1 for class 1 (up movement)
        true_positives = np.sum((predictions == 1) & (actual_movements == 1))
        false_positives = np.sum((predictions == 1) & (actual_movements == 0))
        false_negatives = np.sum((predictions == 0) & (actual_movements == 1))
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Confidence metrics if probabilities available
        confidence_metrics = {}
        if probabilities is not None:
            correct_predictions = predictions == actual_movements
            avg_confidence_correct = np.mean(probabilities[correct_predictions].max(axis=1))
            avg_confidence_incorrect = np.mean(probabilities[~correct_predictions].max(axis=1))
            
            confidence_metrics = {
                'avg_confidence_correct': avg_confidence_correct,
                'avg_confidence_incorrect': avg_confidence_incorrect,
                'confidence_gap': avg_confidence_correct - avg_confidence_incorrect
            }
        
        self.performance_metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'total_predictions': len(predictions),
            'runtime_minutes': (datetime.now() - self.start_time).total_seconds() / 60,
            **confidence_metrics
        }
        
        # Store history
        self.prediction_history.extend(predictions)
        self.actual_movements.extend(actual_movements)
        
        return self.performance_metrics
    
    def calculate_rolling_metrics(self, window_size=100):
        """Calculate rolling performance metrics"""
        if len(self.prediction_history) < window_size:
            return None
        
        predictions = np.array(self.prediction_history[-window_size:])
        actuals = np.array(self.actual_movements[-window_size:])
        
        return self.track_performance(predictions, actuals)
    
    def generate_performance_report(self):
        """Generate comprehensive performance report"""
        report = {
            'overall_metrics': self.performance_metrics,
            'time_metrics': {
                'start_time': self.start_time,
                'current_time': datetime.now(),
                'total_runtime_minutes': (datetime.now() - self.start_time).total_seconds() / 60
            },
            'prediction_stats': {
                'total_predictions': len(self.prediction_history),
                'buy_signals': np.sum(np.array(self.prediction_history) == 1),
                'sell_signals': np.sum(np.array(self.prediction_history) == 0),
                'actual_ups': np.sum(np.array(self.actual_movements) == 1),
                'actual_downs': np.sum(np.array(self.actual_movements) == 0)
            }
        }
        
        return report
    
    def monitor_in_real_time(self, data_stream, model, update_interval=60):
        """Monitor performance in real-time"""
        def monitoring_loop():
            while True:
                try:
                    # Get latest data
                    latest_data = data_stream.get_latest_data()
                    
                    if latest_data:
                        # Make prediction
                        prediction = model.predict(latest_data)
                        probability = model.predict_proba(latest_data)
                        
                        # Store prediction
                        self.prediction_history.append(prediction)
                        
                        # Wait for actual movement (this would need real implementation)
                        time.sleep(update_interval)
                        
                        # Get actual movement and update metrics
                        actual_movement = self.get_actual_movement()  # Would need implementation
                        self.actual_movements.append(actual_movement)
                        
                        # Update metrics
                        self.track_performance(
                            np.array(self.prediction_history[-100:]),
                            np.array(self.actual_movements[-100:])
                        )
                        
                        print(f"📊 Live Accuracy: {self.performance_metrics['accuracy']:.3f}")
                        
                except Exception as e:
                    print(f"Monitoring error: {e}")
                    time.sleep(10)
        
        # Start monitoring thread
        monitor_thread = Thread(target=monitoring_loop, daemon=True)
        monitor_thread.start()
        
        return monitor_thread
    
    def get_actual_movement(self):
        """Get actual price movement (to be implemented based on data source)"""
        # This would connect to real-time data source
        # For now, return random for demonstration
        return np.random.choice([0, 1])
    
    def reset_monitor(self):
        """Reset monitoring metrics"""
        self.performance_metrics = {}
        self.prediction_history = []
        self.actual_movements = []
        self.start_time = datetime.now()