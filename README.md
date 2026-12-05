# Bitcoin AI — 7-year historical research + backtesting

## Features
- Live BTCUSDT spot price and OHLCV candles from Binance public market data.
- Coinbase and CoinGecko spot-price cross-checks.
- Alternative.me Fear & Greed Index.
- RSI, MACD, EMA 20/50/200 and Bollinger Band feature calculations.
- Experimental BUY / SELL / WAIT signal from Random Forest + XGBoost (or Gradient Boosting fallback) + technical filters.
- 7-year Binance BTCUSDT history download for 1h, 4h, or 1d candles.
- Conditional next-candle direction statistics after bullish/bearish/doji candles.
- Chronological walk-forward backtest (no random train/test split): train only on prior data, enter at next candle open, exit after 3 candles.
- Backtest metrics: trade count, win rate, compounded net return, profit factor, max drawdown, average trade, equity curve, downloadable CSV.
- 30-second refresh for the live dashboard.

## Important methodology notes
- Default 7-year backtest interval is 1h. 7 years of 1-minute candles would require millions of rows and thousands of API requests, so this app does not attempt that by default.
- Backtest is a simplified research simulation. It assumes a 0.10% round-trip fee, and does not model slippage, spread, funding, exchange outages, partial fills, or intrabar stop/target ordering.
- It enters at the next candle open and exits at the close after 3 candles. Signals are sampled from walk-forward predictions and overlapping trades are removed.
- “Confidence” is a model score, not a probability of profit. Candle direction frequencies are historical conditional statistics, not forecasts.
- Binance public API may rate-limit or restrict access depending on network/region. Historical data is cached for one hour in Streamlit while the app process remains alive.
- No trading keys are requested and no real orders are placed.

## Run
`pip install -r requirements.txt`
`streamlit run app.py`

## Deploy using a phone
1. Create a GitHub repository.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Deploy the repo at https://share.streamlit.io/
4. Main file: `app.py`.
