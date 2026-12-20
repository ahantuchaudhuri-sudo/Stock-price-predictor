from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

# ----- Settings -----
STOCK = "AAPL"                    # Change ticker as needed
START = "2015-01-01"
END = date.today().isoformat()    # always up to today (was hard-coded to 2024-01-01)
WINDOW = 60                       # days of history used to predict the next day
TRAIN_SPLIT = 0.8                 # first 80% of days train, last 20% test
EPOCHS = 50
BATCH_SIZE = 32
SEED = 42

tf.keras.utils.set_random_seed(SEED)


def load_close_prices(ticker, start, end):
    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker and your internet connection.")
    close = data["Close"].dropna()
    # Newer yfinance versions return a one-column DataFrame instead of a Series
    if close.ndim == 2:
        close = close.iloc[:, 0]
    return close


def make_sequences(scaled, window, first_target):
    """Build (X, y) where each X is `window` past days and y is the next day.
    Targets start at index `first_target`."""
    X, y = [], []
    for i in range(first_target, len(scaled)):
        X.append(scaled[i - window:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, window, 1)
    return X, np.array(y)


def build_model(window):
    model = Sequential([
        Input(shape=(window, 1)),
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def main():
    close = load_close_prices(STOCK, START, END)
    prices = close.to_numpy().reshape(-1, 1)

    # Split by time FIRST. The test set must never be seen during training or scaling.
    train_size = int(len(prices) * TRAIN_SPLIT)
    if train_size <= WINDOW:
        raise ValueError("Not enough data for the chosen WINDOW / TRAIN_SPLIT.")

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(prices[:train_size])          # fit on training data only
    scaled = scaler.transform(prices)

    X_train, y_train = make_sequences(scaled[:train_size], WINDOW, WINDOW)
    # Test windows reach back into the training period so the first test day has a full window
    X_test, y_test = make_sequences(scaled[train_size - WINDOW:], WINDOW, WINDOW)

    model = build_model(WINDOW)
    model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=2,
    )

    predictions = scaler.inverse_transform(model.predict(X_test))
    actual = prices[train_size:]
    dates = close.index[train_size:]

    # Evaluation, including a naive "tomorrow = today" baseline to compare against
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)
    naive = prices[train_size - 1:-1]
    naive_rmse = np.sqrt(mean_squared_error(actual, naive))
    print(f"\nTest RMSE: {rmse:.2f} | MAE: {mae:.2f}")
    print(f"Naive baseline RMSE: {naive_rmse:.2f}  (the model should beat this to be useful)")

    # Next-day prediction from the most recent WINDOW days
    last_window = scaled[-WINDOW:].reshape(1, WINDOW, 1)
    next_price = scaler.inverse_transform(model.predict(last_window))[0, 0]
    print(f"Predicted next close for {STOCK}: {next_price:.2f}")

    # Plot
    plt.figure(figsize=(12, 5))
    plt.plot(dates, actual, color="blue", label="Actual Price")
    plt.plot(dates, predictions, color="red", label="Predicted Price")
    plt.title(f"{STOCK} Stock Price Prediction (test set)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
