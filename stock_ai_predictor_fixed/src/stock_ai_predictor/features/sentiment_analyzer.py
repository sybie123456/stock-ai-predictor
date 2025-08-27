import pandas as pd
import numpy as np
import re
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer as NLTKSentimentAnalyzer
from ..config.settings import config

nltk.download('vader_lexicon')

class AdvancedSentimentAnalyzer:
    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.nltk_analyzer = NLTKSentimentAnalyzer()
        
        try:
            self.financial_sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
                tokenizer="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
            )
        except:
            self.financial_sentiment_pipeline = None
            print("Financial sentiment model not available, using fallback")
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        text = re.sub(r'http\S+', '', text)  # Remove URLs
        text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters
        text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
        text = text.lower().strip()
        
        return text
    
    def analyze_sentiment(self, text):
        """Advanced sentiment analysis with multiple models"""
        cleaned_text = self.clean_text(text)
        if not cleaned_text or len(cleaned_text.split()) < 3:
            return 0.0, 0.0, 0.0  # neutral sentiment
        
        try:
            # Vader Sentiment
            vader_scores = self.vader_analyzer.polarity_scores(cleaned_text)
            
            # NLTK Vader
            nltk_scores = self.nltk_analyzer.polarity_scores(cleaned_text)
            
            # TextBlob
            blob = TextBlob(cleaned_text)
            textblob_sentiment = blob.sentiment.polarity
            
            # Financial transformer (if available)
            if self.financial_sentiment_pipeline and len(cleaned_text) > 10:
                financial_result = self.financial_sentiment_pipeline(cleaned_text[:512])[0]
                financial_sentiment = 1 if financial_result['label'] == 'positive' else -1
            else:
                financial_sentiment = 0
            
            # Weighted combination
            weights = {
                'vader': 0.25,
                'nltk': 0.25,
                'textblob': 0.25,
                'financial': 0.25
            }
            
            combined_sentiment = (
                vader_scores['compound'] * weights['vader'] +
                nltk_scores['compound'] * weights['nltk'] +
                textblob_sentiment * weights['textblob'] +
                financial_sentiment * weights['financial']
            )
            
            confidence = max(
                abs(vader_scores['compound']),
                abs(nltk_scores['compound']),
                abs(textblob_sentiment),
                abs(financial_sentiment)
            )
            
            return combined_sentiment, confidence, len(cleaned_text.split())
            
        except Exception as e:
            print(f"Sentiment analysis error: {e}")
            return 0.0, 0.0, 0
    
    def extract_news_features(self, news_df):
        """Extract features from news articles"""
        if news_df is None or news_df.empty:
            return None
        
        features = []
        
        for _, article in news_df.iterrows():
            title = article.get('title', '')
            description = article.get('description', '')
            content = article.get('content', '')
            
            full_text = f"{title} {description} {content}"
            
            sentiment, confidence, word_count = self.analyze_sentiment(full_text)
            
            features.append({
                'published_at': article.get('publishedAt'),
                'title': title,
                'source': article.get('source', {}).get('name', ''),
                'sentiment': sentiment,
                'confidence': confidence,
                'word_count': word_count,
                'title_length': len(title),
                'has_image': 1 if article.get('urlToImage') else 0,
                'is_major_news': 1 if word_count > 100 and confidence > 0.3 else 0
            })
        
        return pd.DataFrame(features)