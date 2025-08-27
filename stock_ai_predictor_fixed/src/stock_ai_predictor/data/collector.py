import pandas as pd
from alpha_vantage.timeseries import TimeSeries
from newsapi import NewsApiClient
import finnhub
from datetime import datetime, timedelta
import time
from tqdm import tqdm
import yfinance as yf
import os
import sys

# Voeg de src directory toe aan path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Absolute import
from stock_ai_predictor.config.settings import config

class DataCollector:
    def __init__(self):
        self.alpha_vantage_key = config.get('api_keys.alpha_vantage')
        self.newsapi_key = config.get('api_keys.newsapi')
        self.finnhub_key = config.get('api_keys.finnhub')
        
        # Alleen initialiseren als keys aanwezig zijn
        self.ts = None
        self.newsapi = None
        self.finnhub = None
        
        if self.alpha_vantage_key and self.alpha_vantage_key != 'YOUR_ALPHA_VANTAGE_KEY':
            self.ts = TimeSeries(key=self.alpha_vantage_key, output_format='pandas')
        
        if self.newsapi_key and self.newsapi_key != 'YOUR_NEWSAPI_KEY':
            self.newsapi = NewsApiClient(api_key=self.newsapi_key)
        
        if self.finnhub_key and self.finnhub_key != 'YOUR_FINNHUB_KEY':
            self.finnhub = finnhub.Client(api_key=self.finnhub_key)
    
    def get_historical_data(self, symbol, interval='daily', period='5y'):
        """Get historical stock data from multiple sources"""
        try:
            # Gebruik Yahoo Finance als primaire bron
            stock = yf.Ticker(symbol)
            data = stock.history(period=period, interval='1d' if interval == 'daily' else '1h')
            
            if data.empty and self.ts:
                # Fallback to Alpha Vantage
                print("Using Alpha Vantage as fallback...")
                if interval == 'daily':
                    data, _ = self.ts.get_daily(symbol=symbol, outputsize='full')
                else:
                    data, _ = self.ts.get_intraday(symbol=symbol, interval='60min', outputsize='full')
            
            if data.empty:
                print(f"❌ No data found for {symbol}")
                return None
            
            # Zorg voor consistente kolomnamen
            data = data.rename(columns={
                'Open': 'open', 'High': 'high', 'Low': 'low', 
                'Close': 'close', 'Volume': 'volume',
                '1. open': 'open', '2. high': 'high', '3. low': 'low',
                '4. close': 'close', '5. volume': 'volume'
            })
            
            # Behoud alleen de benodigde kolommen
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in required_cols:
                if col not in data.columns:
                    print(f"❌ Missing column: {col}")
                    return None
            
            return data[required_cols].sort_index()
            
        except Exception as e:
            print(f"❌ Error fetching data for {symbol}: {e}")
            return None
    
    def get_news_articles(self, symbol, from_date, to_date):
        """Fetch news articles for specific stock"""
        if not self.newsapi:
            print("❌ NewsAPI not configured")
            return None
            
        try:
            all_articles = []
            current_date = datetime.strptime(from_date, '%Y-%m-%d')
            end_date = datetime.strptime(to_date, '%Y-%m-%d')
            
            print(f"📰 Fetching news for {symbol} from {from_date} to {to_date}")
            
            with tqdm(total=(end_date - current_date).days) as pbar:
                while current_date <= end_date:
                    next_date = current_date + timedelta(days=7)
                    if next_date > end_date:
                        next_date = end_date
                    
                    try:
                        articles = self.newsapi.get_everything(
                            q=symbol,
                            from_param=current_date.strftime('%Y-%m-%d'),
                            to=next_date.strftime('%Y-%m-%d'),
                            language='en',
                            sort_by='relevancy',
                            page_size=100
                        )
                        all_articles.extend(articles.get('articles', []))
                    except Exception as e:
                        print(f"❌ News API error: {e}")
                    
                    current_date = next_date + timedelta(days=1)
                    pbar.update(7)
                    time.sleep(0.2)  # Rate limiting
            
            return pd.DataFrame(all_articles) if all_articles else None
            
        except Exception as e:
            print(f"❌ Error fetching news: {e}")
            return None
    
    def get_company_info(self, symbol):
        """Get company fundamental information"""
        try:
            if self.finnhub:
                info = self.finnhub.company_profile2(symbol=symbol)
                return info
            else:
                # Fallback to Yahoo Finance
                stock = yf.Ticker(symbol)
                info = stock.info
                # Filter alleen relevante info
                relevant_keys = ['longName', 'sector', 'industry', 'marketCap', 
                               'trailingPE', 'forwardPE', 'dividendYield']
                return {k: info.get(k) for k in relevant_keys if k in info}
        except Exception as e:
            print(f"❌ Error fetching company info: {e}")
            return None