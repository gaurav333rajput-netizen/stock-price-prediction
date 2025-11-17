# 📈 CSI 300 Stock Price Prediction using LSTM

This project uses a Long Short-Term Memory (LSTM) neural network to predict the closing prices of the CSI 300 index based on historical data. The model is trained on 5 years of daily stock data and evaluated using standard regression metrics.

---

## 📊 Dataset

- **Source**: CSI 300 index (5-year historical data)
- **Features used**: Date, Open, High, Low, Close
- **Preprocessing**:
  - Removed thousands separators (commas)
  - Converted string values to floats
  - Used only the `Close` price for prediction
  - Normalized data using `MinMaxScaler`
  - Created sequences of 60 days for time series input

---

## 🧠 Model Architecture

- **Type**: LSTM (Sequential)
- **Layers**:
  - LSTM layer with 32 units
  - Dropout layer (rate = 0.2)
  - Dense output layer
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam
- **Training**: 30 epochs, batch size 16, early stopping enabled

---

## 📈 Evaluation Metrics

| Metric       | Description                                                                 |
|--------------|-----------------------------------------------------------------------------|
| RMSE         | Root Mean Squared Error – penalizes large errors more than MAE             |
| MAE          | Mean Absolute Error – average absolute difference between predicted and actual |
| R² Score     | Measures how well predictions explain variance in actual prices (0–1 scale) |
| Accuracy     | Custom formula: `100 - (MAE / mean(actual) * 100)`                          |

### Example Output:
RMSE: 56.78
MAE: 44.08
R² Score: 0.30
Accuracy: 99.04%

---

## ⚠️ Why Accuracy Is Misleading

The accuracy formula used here is:
```python
accuracy = 100 - (mae / np.mean(actual_prices) * 100)