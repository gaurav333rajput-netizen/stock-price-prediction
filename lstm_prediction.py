import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping
import os

# Load and clean dataset
df = pd.read_csv('stock.csv')

# Remove commas and convert to float
for col in ['Open', 'High', 'Low', 'Close']:
    df[col] = df[col].replace(',', '', regex=True).astype(float)

# Parse date
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
df.sort_values('Date', inplace=True)
df.set_index('Date', inplace=True)

# Use only 'Close' for prediction
data = df['Close'].values.reshape(-1, 1)

# Normalize
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Create sequences
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i])
    return np.array(X), np.array(y)

seq_len = 60
X, y = create_sequences(scaled_data, seq_len)

# Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build LSTM model
model = Sequential([
    LSTM(32, return_sequences=False, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# Train
early_stop = EarlyStopping(monitor='loss', patience=10)
model.fit(X_train, y_train, epochs=30, batch_size=16, callbacks=[early_stop])

# Save model
os.makedirs('model', exist_ok=True)
model.save('model/lstm_model.h5')

# Predict
predicted = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(y_test)

# Metrics
rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
mae = mean_absolute_error(actual_prices, predicted_prices)
r2 = r2_score(actual_prices, predicted_prices)
accuracy = 100 - (mae / np.mean(actual_prices) * 100)

print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R² Score: {r2:.2f}")
print(f"Accuracy: {accuracy:.2f}%")

# Plot
plt.figure(figsize=(10,6))
plt.plot(actual_prices, label='Actual')
plt.plot(predicted_prices, label='Predicted')
plt.title('CSI 300: Actual vs Predicted Prices (LSTM)')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
os.makedirs('plots', exist_ok=True)
plt.savefig('plots/actual_vs_predicted.png')
plt.show()