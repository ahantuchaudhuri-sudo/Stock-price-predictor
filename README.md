<img width="2200" height="1902" alt="app-preview_1" src="https://github.com/user-attachments/assets/512fb125-535c-43da-bc2a-04c52741e607" />
https://ahantuchaudhuri-sudo.github.io/Stock-price-predictor/

# Stock Price Predictor (LSTM)

This machine learning project predicts the next-day closing price of a stock using an LSTM deep learning model.

### Features
- Fetches real stock data from Yahoo Finance (up to today)
- Splits the data by time into train and test sets (no data leakage)
- Scales the data using the training set only
- Trains an LSTM model with early stopping
- Reports RMSE/MAE and compares against a naive "tomorrow = today" baseline
- Visualizes actual vs predicted prices on the test set

### Installation
```
pip install -r requirements.txt
```

### Run
```
python stock_price_predictor.py
```
Change `STOCK` at the top of the script to use a different ticker.

> **Disclaimer:** This is a learning project, not financial advice. Stock prices are very hard to predict.
