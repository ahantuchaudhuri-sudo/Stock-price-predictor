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


### Understanding the output

- **Test RMSE** and **MAE** measure prediction error in price units on the held-out period. Lower values are better.
- **Naive baseline RMSE** uses the previous close as the prediction. Compare it with test RMSE to see whether the model improves on that baseline.
- **Predicted next close** is a single estimate based on the most recent window of closes. It is uncertain and should not be used as trading advice.


### Configuration

The settings near the top of `stock_price_predictor.py` control the experiment.

| Setting | Default | Purpose |
| --- | --- | --- |
| `STOCK` | `AAPL` | Yahoo Finance ticker to download |
| `START` | `2015-01-01` | Start of the historical data range |
| `WINDOW` | `60` | Number of previous trading closes per input |
| `TRAIN_SPLIT` | `0.8` | Fraction of observations reserved for training |
| `EPOCHS` | `50` | Maximum training epochs |
| `BATCH_SIZE` | `32` | Training batch size |
| `SEED` | `42` | Random seed for TensorFlow |

The end date is set to today automatically. Keep `TRAIN_SPLIT` between 0 and 1 and ensure the training portion contains more observations than `WINDOW`.


### Troubleshooting

- If Python cannot import a dependency, run `python -m pip install -r requirements.txt` using the same Python environment that runs the script.
- If Yahoo Finance returns no data, check the ticker and date range in the settings, then retry when the data service is available.
- If the script reports insufficient data, choose an earlier `START` date or reduce `WINDOW` while keeping enough observations for training.


### How the evaluation works

1. The script downloads adjusted closing prices from Yahoo Finance. Dates correspond to available trading sessions.
2. It splits the observations chronologically using `TRAIN_SPLIT` and fits the scaler on the training portion.
3. Each input contains `WINDOW` past closes and predicts the next observed close. Test windows can include earlier training observations.
4. The chart compares one-step predictions with actual closes on the held-out period. The separate next-close estimate uses the latest available window.

The held-out chart is not a multi-day forecast. Results can vary across tickers and time periods.


### Optional virtual environment

To isolate dependencies, create and activate a virtual environment before installing requirements. On macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` before installing. Run `deactivate` when finished.


### Evaluation limitations

The final test period is held out chronologically. Compare the LSTM and the previous-close baseline on the same dates and in the same price units. A low error alone does not establish an improvement over the baseline. Repeatedly selecting settings using test results makes that test less independent.

Early stopping uses the last 10% of the supplied training samples for validation. The scaler is fitted on the full training portion, so validation observations influence its range. For a stricter validation experiment, fit the scaler only on the earlier training subset.

Yahoo Finance adjusted closes can differ from prices traded on the day and may change after corporate actions or data corrections. One historical test period cannot establish future performance. Walk-forward evaluation can provide a broader historical check.
