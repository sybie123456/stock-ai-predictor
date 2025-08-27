import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (LSTM, Dense, Input, Dropout, 
                                   Attention, Concatenate, BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau, 
                                      ModelCheckpoint, TensorBoard)
import numpy as np
from ..config.settings import config

class DeepLearningPredictor:
    def __init__(self, lookback_days=30, feature_count=50):
        self.lookback = lookback_days
        self.feature_count = feature_count
        self.model = self._build_advanced_model()
        self.history = None
    
    def _build_advanced_model(self):
        """Build advanced LSTM model with attention and multiple inputs"""
        # Main price/volume input
        main_input = Input(shape=(self.lookback, self.feature_count - 10), 
                          name='main_input')
        
        # Technical indicators input
        tech_input = Input(shape=(self.lookback, 10), name='tech_input')
        
        # Main LSTM branch
        lstm1 = LSTM(64, return_sequences=True, dropout=0.3)(main_input)
        lstm1 = BatchNormalization()(lstm1)
        
        lstm2 = LSTM(32, return_sequences=True, dropout=0.3)(lstm1)
        lstm2 = BatchNormalization()(lstm2)
        
        # Technical indicators branch
        tech_dense = Dense(16, activation='relu')(tech_input)
        tech_dense = BatchNormalization()(tech_dense)
        
        # Attention mechanism
        attention = Attention()([lstm2, lstm2])
        
        # Concatenate all features
        concatenated = Concatenate()([lstm2, attention, tech_dense])
        
        # Dense layers
        dense1 = Dense(64, activation='relu')(concatenated)
        dense1 = Dropout(0.4)(dense1)
        dense1 = BatchNormalization()(dense1)
        
        dense2 = Dense(32, activation='relu')(dense1)
        dense2 = Dropout(0.3)(dense2)
        dense2 = BatchNormalization()(dense2)
        
        # Output layer
        output_layer = Dense(1, activation='sigmoid', name='output')(dense2)
        
        model = Model(inputs=[main_input, tech_input], outputs=output_layer)
        
        model.compile(
            optimizer=Adam(learning_rate=config.get('model_settings.learning_rate', 0.001)),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def prepare_sequences(self, X, y):
        """Prepare sequences for LSTM training"""
        from sklearn.model_selection import train_test_split
        
        sequences = []
        targets = []
        
        for i in range(self.lookback, len(X)):
            sequences.append(X[i-self.lookback:i])
            targets.append(y[i])
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        
        # Split into main features and technical indicators
        X_main = sequences[:, :, :-10]  # All except last 10 features
        X_tech = sequences[:, :, -10:]  # Last 10 features (technical indicators)
        
        return train_test_split(
            [X_main, X_tech], targets, 
            test_size=config.get('data_settings.test_size', 0.2),
            shuffle=False
        )
    
    def train(self, X, y):
        """Train the deep learning model"""
        (X_main_train, X_main_val, 
         X_tech_train, X_tech_val, 
         y_train, y_val) = self.prepare_sequences(X, y)
        
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=8, verbose=1),
            ModelCheckpoint(
                'best_model.h5',
                save_best_only=True,
                monitor='val_loss',
                mode='min'
            ),
            TensorBoard(log_dir='./logs', histogram_freq=1)
        ]
        
        self.history = self.model.fit(
            [X_main_train, X_tech_train], y_train,
            validation_data=([X_main_val, X_tech_val], y_val),
            epochs=config.get('model_settings.epochs', 100),
            batch_size=config.get('model_settings.batch_size', 32),
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X_recent):
        """Make predictions using the trained model"""
        if len(X_recent) != self.lookback:
            raise ValueError(f"Input must have length {self.lookback}")
        
        X_recent = np.array(X_recent)
        X_main = X_recent[:, :-10].reshape(1, self.lookback, -1)
        X_tech = X_recent[:, -10:].reshape(1, self.lookback, -1)
        
        prediction = self.model.predict([X_main, X_tech])
        return prediction[0][0]