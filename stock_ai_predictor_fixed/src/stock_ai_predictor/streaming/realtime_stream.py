import websocket
import json
import threading
import time
import pandas as pd
from datetime import datetime
from ..config.settings import config

class RealTimeDataStream:
    def __init__(self, symbols=None):
        self.symbols = symbols or config.get('streaming_settings.symbols', ["AAPL", "MSFT", "GOOGL", "AMZN"])
        self.finnhub_key = config.get('api_keys.finnhub')
        self.ws = None
        self.data_buffer = {}
        self.callbacks = []
        self.is_connected = False
        
    def on_message(self, ws, message):
        """Process incoming WebSocket messages"""
        try:
            data = json.loads(message)
            
            if data.get('type') == 'trade':
                symbol = data['data'][0]['s']
                price = data['data'][0]['p']
                volume = data['data'][0]['v']
                timestamp = datetime.fromtimestamp(data['data'][0]['t'] / 1000)
                
                # Update data buffer
                if symbol not in self.data_buffer:
                    self.data_buffer[symbol] = []
                
                self.data_buffer[symbol].append({
                    'timestamp': timestamp,
                    'price': price,
                    'volume': volume,
                    'symbol': symbol
                })
                
                # Keep only recent data
                if len(self.data_buffer[symbol]) > 1000:
                    self.data_buffer[symbol] = self.data_buffer[symbol][-500:]
                
                # Notify callbacks
                for callback in self.callbacks:
                    callback({
                        'symbol': symbol,
                        'price': price,
                        'volume': volume,
                        'timestamp': timestamp,
                        'type': 'trade'
                    })
            
            elif data.get('type') == 'ping':
                # Respond to ping to keep connection alive
                ws.send(json.dumps({'type': 'pong'}))
                
        except Exception as e:
            print(f"Error processing message: {e}")
    
    def on_error(self, ws, error):
        print(f"WebSocket error: {error}")
        self.is_connected = False
        
    def on_close(self, ws, close_status_code, close_msg):
        print(f"WebSocket connection closed: {close_msg}")
        self.is_connected = False
        
    def on_open(self, ws):
        print("WebSocket connection established")
        self.is_connected = True
        
        # Subscribe to symbols
        for symbol in self.symbols:
            subscribe_message = {
                'type': 'subscribe',
                'symbol': symbol
            }
            ws.send(json.dumps(subscribe_message))
            print(f"Subscribed to {symbol}")
    
    def start_stream(self):
        """Start real-time data stream"""
        if not self.finnhub_key:
            print("Finnhub API key not configured")
            return None
        
        websocket.enableTrace(False)
        self.ws = websocket.WebSocketApp(
            f"wss://ws.finnhub.io?token={self.finnhub_key}",
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close,
            on_open=self.on_open
        )
        
        # Start in separate thread
        wst = threading.Thread(target=self.ws.run_forever)
        wst.daemon = True
        wst.start()
        
        # Wait for connection
        timeout = 10
        start_time = time.time()
        while not self.is_connected and time.time() - start_time < timeout:
            time.sleep(0.1)
        
        if self.is_connected:
            print("Real-time stream started successfully")
        else:
            print("Failed to start real-time stream")
        
        return wst
    
    def stop_stream(self):
        """Stop the WebSocket connection"""
        if self.ws:
            self.ws.close()
            self.is_connected = False
    
    def subscribe(self, symbol):
        """Subscribe to a new symbol"""
        if self.is_connected and symbol not in self.symbols:
            subscribe_message = {
                'type': 'subscribe',
                'symbol': symbol
            }
            self.ws.send(json.dumps(subscribe_message))
            self.symbols.append(symbol)
            print(f"Subscribed to {symbol}")
    
    def unsubscribe(self, symbol):
        """Unsubscribe from a symbol"""
        if self.is_connected and symbol in self.symbols:
            unsubscribe_message = {
                'type': 'unsubscribe',
                'symbol': symbol
            }
            self.ws.send(json.dumps(unsubscribe_message))
            self.symbols.remove(symbol)
            print(f"Unsubscribed from {symbol}")
    
    def add_callback(self, callback):
        """Add a callback function for new data"""
        self.callbacks.append(callback)
    
    def remove_callback(self, callback):
        """Remove a callback function"""
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def get_latest_data(self, symbol=None, lookback=10):
        """Get latest data for symbol(s)"""
        if symbol:
            if symbol in self.data_buffer:
                return self.data_buffer[symbol][-lookback:]
            return []
        else:
            return {s: self.data_buffer.get(s, [])[-lookback:] for s in self.symbols}
    
    def get_current_price(self, symbol):
        """Get current price for symbol"""
        if symbol in self.data_buffer and self.data_buffer[symbol]:
            return self.data_buffer[symbol][-1]['price']
        return None
    
    def get_price_history(self, symbol, minutes=5):
        """Get price history for specified time window"""
        if symbol not in self.data_buffer:
            return []
        
        cutoff_time = datetime.now() - pd.Timedelta(minutes=minutes)
        return [d for d in self.data_buffer[symbol] if d['timestamp'] >= cutoff_time]
    
    def calculate_moving_average(self, symbol, window=10):
        """Calculate moving average from real-time data"""
        data = self.get_latest_data(symbol, window)
        if not data:
            return None
        
        prices = [d['price'] for d in data]
        return sum(prices) / len(prices)