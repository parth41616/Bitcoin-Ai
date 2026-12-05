import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
from streamlit_autorefresh import st_autorefresh
from datetime import datetime, timezone

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

st.set_page_config(page_title="Bitcoin AI", page_icon="₿", layout="wide")

# -------------------- UI --------------------
st.markdown("""
<style>
.stApp {background: #0b1220; color: #e5e7eb;}
[data-testid="stMetric"] {background:#172235; padding:14px; border:1px solid #29364b; border-radius:12px;}
div[data-testid="stAlert"] {border-radius:10px;}
h1,h2,h3 {color:#f5c542;}
.small-muted {color:#9ca3af;font-size:0.85rem;}
.signal-buy {color:#22c55e;font-size:1.7rem;font-weight:800;}
.signal-sell {color:#ef4444;font-size:1.7rem;font-weight:800;}
.signal-wait {color:#facc15;font-size:1.7rem;font-weight:800;}
</style>
""", unsafe_allow_html=True)

st.title("₿ Bitcoin AI")
st.caption("BTC market dashboard • Multi-source prices • Ensemble analysis • Educational tool, not financial advice")

with st.sidebar:
    st.header("Settings")
    timeframe = st.selectbox("Analysis timeframe", ["1m", "5m", "15m", "1h", "4h"], index=2)
    refresh_seconds = st.selectbox("Auto refresh", [30, 60, 300], index=0)
    st.divider()
    history_interval = st.selectbox("7-year backtest candle", ["1h", "4h", "1d"], index=0)
    run_backtest = st.checkbox("Run 7-year backtest", value=True)
    st.caption("Auto refresh updates market data. Model signals are estimates, not guarantees.")
    if st.button("Refresh now", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# -------------------- API HELPERS --------------------
BINANCE_BASES = [
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://data-api.binance.vision",
]
INTERVAL_MAP = {"1m":"1m", "5m":"5m", "15m":"15m", "1h":"1h", "4h":"4h"}

def get_json(url, params=None, timeout=10):
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent":"BitcoinAI/1.0"})
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=20, show_spinner=False)
def fetch_binance_klines(interval, limit=500):
    errors = []
    for base in BINANCE_BASES:
        try:
            data = get_json(base + "/api/v3/klines",
                            {"symbol":"BTCUSDT", "interval":interval, "limit":limit})
            cols = ["open_time","open","high","low","close","volume","close_time",
                    "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
            df = pd.DataFrame(data, columns=cols)
            for c in ["open","high","low","close","volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            return df[["time","open","high","low","close","volume"]].dropna()
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("Binance market data unavailable: " + " | ".join(errors[-2:]))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_seven_year_history(interval):
    """Paginate Binance public klines; returns up to ~7 years of candles."""
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc).timestamp() - 7 * 365.25 * 86400) * 1000)
    rows = []
    cursor = start_ms
    errors = []
    for base in BINANCE_BASES:
        rows = []
        cursor = start_ms
        try:
            while cursor < end_ms:
                payload = get_json(
                    base + "/api/v3/klines",
                    {"symbol": "BTCUSDT", "interval": interval,
                     "startTime": cursor, "endTime": end_ms, "limit": 1000},
                    timeout=20
                )
                if not payload:
                    break
                rows.extend(payload)
                next_cursor = int(payload[-1][0]) + 1
                if next_cursor <= cursor:
                    break
                cursor = next_cursor
                if len(payload) < 1000:
                    break
                time.sleep(0.08)  # gentle pacing for public API
            if rows:
                cols = ["open_time","open","high","low","close","volume","close_time",
                        "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
                hist = pd.DataFrame(rows, columns=cols)
                for c in ["open","high","low","close","volume"]:
                    hist[c] = pd.to_numeric(hist[c], errors="coerce")
                hist["time"] = pd.to_datetime(hist["open_time"], unit="ms", utc=True)
                hist = hist[["time","open","high","low","close","volume"]].dropna()
                return hist.drop_duplicates("time").sort_values("time").reset_index(drop=True)
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("Could not download 7-year Binance history: " + " | ".join(errors[-2:]))

@st.cache_data(ttl=20, show_spinner=False)
def fetch_binance_price():
    errors = []
    for base in BINANCE_BASES:
        try:
            j = get_json(base + "/api/v3/ticker/price", {"symbol":"BTCUSDT"})
            return float(j["price"])
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("Binance price unavailable: " + " | ".join(errors[-2:]))

@st.cache_data(ttl=30, show_spinner=False)
def fetch_coinbase_price():
    j = get_json("https://api.exchange.coinbase.com/products/BTC-USD/ticker")
    return float(j["price"])

@st.cache_data(ttl=60, show_spinner=False)
def fetch_coingecko():
    j = get_json("https://api.coingecko.com/api/v3/simple/price",
                 {"ids":"bitcoin", "vs_currencies":"usd", "include_24hr_change":"true",
                  "include_market_cap":"true", "include_24hr_vol":"true"})
    b = j["bitcoin"]
    return float(b["usd"]), float(b.get("usd_24h_change", 0)), float(b.get("usd_market_cap", 0)), float(b.get("usd_24h_vol", 0))

@st.cache_data(ttl=300, show_spinner=False)
def fetch_fear_greed():
    j = get_json("https://api.alternative.me/fng/?limit=1")
    row = j["data"][0]
    return int(row["value"]), row["value_classification"]

# -------------------- INDICATORS + MODEL --------------------
def add_indicators(df):
    x = df.copy()
    x["return"] = x["close"].pct_change()
    x["ema20"] = x["close"].ewm(span=20, adjust=False).mean()
    x["ema50"] = x["close"].ewm(span=50, adjust=False).mean()
    x["ema200"] = x["close"].ewm(span=200, adjust=False).mean()
    delta = x["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - (100 / (1 + rs))
    ema12 = x["close"].ewm(span=12, adjust=False).mean()
    ema26 = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = ema12 - ema26
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    mid = x["close"].rolling(20).mean()
    std = x["close"].rolling(20).std()
    x["bb_upper"] = mid + 2 * std
    x["bb_lower"] = mid - 2 * std
    x["vol_ma20"] = x["volume"].rolling(20).mean()
    x["momentum"] = x["close"].pct_change(5)
    x["volatility"] = x["return"].rolling(20).std()
    return x

FEATURES = ["return","rsi","macd","macd_signal","ema20","ema50","ema200",
            "volume","vol_ma20","momentum","volatility"]

def ensemble_signal(raw):
    x = add_indicators(raw).replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(x) < 230:
        raise RuntimeError("Not enough candle history to train the model. Try another timeframe.")
    # Predict whether close after 3 candles is higher than current close.
    horizon = 3
    x["target"] = (x["close"].shift(-horizon) > x["close"]).astype(int)
    train = x.iloc[:-horizon].copy()
    latest = x.iloc[[-1]].copy()
    train = train.dropna(subset=FEATURES + ["target"])
    if len(train) < 150:
        raise RuntimeError("Not enough clean training rows.")
    X, y = train[FEATURES], train["target"]
    X_latest = latest[FEATURES]

    rf = RandomForestClassifier(n_estimators=180, max_depth=7, min_samples_leaf=4,
                                class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_prob = float(rf.predict_proba(X_latest)[0][1])

    if XGBOOST_AVAILABLE:
        xgb = XGBClassifier(n_estimators=140, max_depth=3, learning_rate=0.04,
                            subsample=0.85, colsample_bytree=0.85,
                            objective="binary:logistic", eval_metric="logloss",
                            random_state=42, n_jobs=2)
        xgb.fit(X, y)
        xgb_prob = float(xgb.predict_proba(X_latest)[0][1])
        model_name = "Random Forest + XGBoost + Technical Analysis"
    else:
        # Deployment-safe fallback if xgboost cannot be installed.
        fallback = Pipeline([("scale", StandardScaler()),
                             ("model", HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                                       learning_rate=0.06, random_state=42))])
        fallback.fit(X, y)
        xgb_prob = float(fallback.predict_proba(X_latest)[0][1])
        model_name = "Random Forest + Gradient Boosting fallback + Technical Analysis"

    last = x.iloc[-1]
    tech_score = 0
    tech_score += 1 if last["ema20"] > last["ema50"] else -1
    tech_score += 1 if last["close"] > last["ema200"] else -1
    tech_score += 1 if last["macd"] > last["macd_signal"] else -1
    tech_score += 1 if 50 <= last["rsi"] <= 70 else (-1 if last["rsi"] < 45 or last["rsi"] > 75 else 0)
    tech_prob = 0.5 + tech_score * 0.075
    combined = 0.40 * rf_prob + 0.40 * xgb_prob + 0.20 * tech_prob

    if combined >= 0.58 and tech_score >= 1:
        signal = "BUY"
    elif combined <= 0.42 and tech_score <= -1:
        signal = "SELL"
    else:
        signal = "WAIT"

    price = float(last["close"])
    # ATR-like volatility estimate for risk levels; 1.5% fallback.
    tr = pd.concat([(x["high"]-x["low"]),
                    (x["high"]-x["close"].shift()).abs(),
                    (x["low"]-x["close"].shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        atr = price * 0.015
    risk = max(atr * 1.5, price * 0.003)
    if signal == "BUY":
        sl = price - risk
        tps = [price + risk, price + 2*risk, price + 3*risk]
    elif signal == "SELL":
        sl = price + risk
        tps = [price - risk, price - 2*risk, price - 3*risk]
    else:
        sl = np.nan
        tps = [np.nan, np.nan, np.nan]

    return {
        "signal":signal, "price":price, "confidence":round(max(combined, 1-combined)*100, 1),
        "rf_prob":rf_prob, "xgb_prob":xgb_prob, "tech_score":tech_score,
        "rsi":float(last["rsi"]), "macd":float(last["macd"]),
        "macd_signal":float(last["macd_signal"]), "ema20":float(last["ema20"]),
        "ema50":float(last["ema50"]), "ema200":float(last["ema200"]),
        "sl":sl, "tps":tps, "model_name":model_name, "data":x
    }


@st.cache_data(ttl=3600, show_spinner=False)
def candle_direction_analysis(raw):
    d = raw.copy()
    d["next_return"] = d["close"].shift(-1) / d["close"] - 1
    d["candle_type"] = np.where(d["close"] > d["open"], "Bullish candle",
                         np.where(d["close"] < d["open"], "Bearish candle", "Doji"))
    d = d.dropna(subset=["next_return"])
    rows = []
    for label, grp in d.groupby("candle_type"):
        rows.append({
            "Previous candle": label,
            "Samples": len(grp),
            "Next candle UP %": round((grp["next_return"] > 0).mean() * 100, 2),
            "Next candle DOWN %": round((grp["next_return"] < 0).mean() * 100, 2),
            "Avg next return %": round(grp["next_return"].mean() * 100, 4)
        })
    return pd.DataFrame(rows)

@st.cache_data(ttl=3600, show_spinner=False)
def run_walk_forward_backtest(raw, batch_size=2500, horizon=3, fee_pct=0.10):
    """
    Chronological walk-forward test. Models only train on candles before each
    prediction block; trade enters at next candle open and exits after horizon.
    Fee is a configurable round-trip percentage assumption.
    """
    d = add_indicators(raw).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    d["target"] = (d["close"].shift(-horizon) > d["close"]).astype(int)
    d = d.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    if len(d) < 3500:
        raise RuntimeError(f"Only {len(d):,} usable candles. Need at least 3,500 for this walk-forward test.")
    warmup = 2500
    predictions = []
    for start in range(warmup, len(d) - horizon, batch_size):
        end = min(start + batch_size, len(d) - horizon)
        train_end = start - horizon
        train = d.iloc[:train_end]
        test = d.iloc[start:end]
        if len(train) < 1000 or test.empty:
            continue
        X, y = train[FEATURES], train["target"].astype(int)
        rf = RandomForestClassifier(n_estimators=100, max_depth=7, min_samples_leaf=5,
                                    class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(X, y)
        p_rf = rf.predict_proba(test[FEATURES])[:, 1]
        if XGBOOST_AVAILABLE:
            xgb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.04,
                                subsample=0.85, colsample_bytree=0.85,
                                objective="binary:logistic", eval_metric="logloss",
                                random_state=42, n_jobs=2)
            xgb.fit(X, y)
            p_xgb = xgb.predict_proba(test[FEATURES])[:, 1]
        else:
            gb = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                                 learning_rate=0.06, random_state=42)
            gb.fit(X, y)
            p_xgb = gb.predict_proba(test[FEATURES])[:, 1]
        tech = (
            (test["ema20"] > test["ema50"]).astype(int) * 2 - 1
            + (test["close"] > test["ema200"]).astype(int) * 2 - 1
            + (test["macd"] > test["macd_signal"]).astype(int) * 2 - 1
        )
        # Technical filter is deliberately conservative.
        combined = 0.4 * p_rf + 0.4 * p_xgb + 0.2 * (0.5 + tech * 0.075)
        sig = np.where((combined >= 0.58) & (tech >= 1), 1,
              np.where((combined <= 0.42) & (tech <= -1), -1, 0))
        for j, idx in enumerate(test.index):
            if sig[j] == 0 or idx + horizon >= len(d):
                continue
            entry = float(d.loc[idx + 1, "open"])
            exit_price = float(d.loc[idx + horizon, "close"])
            gross = (exit_price / entry - 1) * 100 * int(sig[j])
            net = gross - fee_pct
            predictions.append({
                "Entry time": d.loc[idx + 1, "time"],
                "Side": "LONG" if sig[j] == 1 else "SHORT",
                "Entry": entry, "Exit": exit_price,
                "Gross return %": gross, "Net return %": net
            })
    trades = pd.DataFrame(predictions)
    if trades.empty:
        raise RuntimeError("No qualifying trades were generated. Try a different timeframe.")
    # Remove overlapping trades so the equity curve represents one position at a time.
    trades = trades.sort_values("Entry time").reset_index(drop=True)
    chosen = []
    next_allowed = None
    for _, row in trades.iterrows():
        if next_allowed is None or row["Entry time"] >= next_allowed:
            chosen.append(row)
            entry_idx = raw.index[raw["time"] == row["Entry time"]]
            if len(entry_idx):
                pos = int(entry_idx[0])
                next_allowed = raw.iloc[min(pos + horizon, len(raw)-1)]["time"]
    trades = pd.DataFrame(chosen)
    if trades.empty:
        raise RuntimeError("No non-overlapping trades available.")
    trades["Equity"] = (1 + trades["Net return %"] / 100).cumprod()
    wins = trades[trades["Net return %"] > 0]
    losses = trades[trades["Net return %"] < 0]
    gross_profit = wins["Net return %"].sum()
    gross_loss = abs(losses["Net return %"].sum())
    running_peak = trades["Equity"].cummax()
    drawdown = (trades["Equity"] / running_peak - 1) * 100
    stats = {
        "Trades": len(trades),
        "Win rate %": round((trades["Net return %"] > 0).mean() * 100, 2),
        "Net return %": round((trades["Equity"].iloc[-1] - 1) * 100, 2),
        "Profit factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf"),
        "Max drawdown %": round(drawdown.min(), 2),
        "Average trade %": round(trades["Net return %"].mean(), 4),
        "Fee assumption (round trip) %": fee_pct
    }
    return stats, trades

# -------------------- DASHBOARD --------------------
st_autorefresh(interval=int(refresh_seconds) * 1000, key="bitcoin_ai_refresh")
try:
    with st.spinner("Loading live Bitcoin market data..."):
        candles = fetch_binance_klines(INTERVAL_MAP[timeframe])
        binance_price = fetch_binance_price()
    st.success("Binance market data connected")
except Exception as e:
    st.error(f"Could not load Binance data: {e}")
    st.info("Check your internet connection. If Binance is restricted on your network, try again later.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("BTC / USDT (Binance)", f"${binance_price:,.2f}")
try:
    cb_price = fetch_coinbase_price()
    col2.metric("BTC / USD (Coinbase)", f"${cb_price:,.2f}",
                f"{cb_price-binance_price:+,.2f} vs Binance")
except Exception:
    col2.metric("Coinbase", "Unavailable", help="Coinbase endpoint did not respond.")
try:
    cg_price, change24, marketcap, volume24 = fetch_coingecko()
    col3.metric("CoinGecko BTC", f"${cg_price:,.2f}", f"{change24:+.2f}% 24h")
    col4.metric("24h Volume", f"${volume24:,.0f}")
except Exception:
    col3.metric("CoinGecko", "Unavailable")
    col4.metric("24h Volume", "Unavailable")

try:
    fng, fng_label = fetch_fear_greed()
    st.metric("Crypto Fear & Greed", f"{fng} / 100", fng_label)
except Exception:
    st.caption("Fear & Greed index temporarily unavailable.")

st.divider()
st.subheader(f"AI Trading Analysis — {timeframe}")

try:
    result = ensemble_signal(candles)
except Exception as e:
    st.error(f"AI analysis could not run: {e}")
    st.stop()

signal_class = {"BUY":"signal-buy", "SELL":"signal-sell", "WAIT":"signal-wait"}[result["signal"]]
st.markdown(f'<div class="{signal_class}">AI SIGNAL: {result["signal"]}</div>', unsafe_allow_html=True)
st.caption(f"Model ensemble: {result['model_name']} • Estimated model agreement/confidence: {result['confidence']}% (not a probability of profit)")

if result["signal"] != "WAIT":
    a,b,c,d = st.columns(4)
    a.metric("Entry reference", f"${result['price']:,.2f}")
    b.metric("Stop Loss", f"${result['sl']:,.2f}")
    c.metric("Target 1", f"${result['tps'][0]:,.2f}")
    d.metric("Target 2", f"${result['tps'][1]:,.2f}")
    st.metric("Target 3", f"${result['tps'][2]:,.2f}")
else:
    st.info("No clear setup. WAIT signal — no entry/SL/TP is recommended right now.")

m1,m2,m3,m4 = st.columns(4)
m1.metric("RSI (14)", f"{result['rsi']:.2f}")
m2.metric("MACD", f"{result['macd']:.2f}")
m3.metric("EMA 20", f"${result['ema20']:,.2f}")
m4.metric("EMA 50", f"${result['ema50']:,.2f}")
st.metric("EMA 200", f"${result['ema200']:,.2f}")


st.divider()
st.header("7-Year Historical Analysis & Backtesting")
st.caption("Historical Binance BTCUSDT candles. Backtest uses chronological walk-forward training, next-candle-open entry, 3-candle holding period, and an assumed 0.10% round-trip fee. Past results do not predict future returns.")

if run_backtest:
    try:
        with st.spinner(f"Downloading up to 7 years of {history_interval} candles from Binance (may take a few minutes)..."):
            hist7 = fetch_seven_year_history(history_interval)
        years = (hist7["time"].max() - hist7["time"].min()).days / 365.25
        st.success(f"Loaded {len(hist7):,} candles covering approximately {years:.1f} years ({hist7['time'].min().date()} to {hist7['time'].max().date()}).")
        st.subheader("What tends to happen after each candle?")
        dir_stats = candle_direction_analysis(hist7)
        st.dataframe(dir_stats, use_container_width=True, hide_index=True)
        st.caption("These are historical conditional frequencies only; they are not a reliable prediction of the next candle.")
        with st.spinner("Running chronological walk-forward backtest. This may take a while..."):
            stats, trades = run_walk_forward_backtest(hist7)
        st.subheader("Backtest Performance")
        k1,k2,k3,k4 = st.columns(4)
        k1.metric("Total trades", f"{stats['Trades']:,}")
        k2.metric("Win rate", f"{stats['Win rate %']:.2f}%")
        k3.metric("Net return", f"{stats['Net return %']:.2f}%")
        k4.metric("Max drawdown", f"{stats['Max drawdown %']:.2f}%")
        k5,k6,k7 = st.columns(3)
        k5.metric("Profit factor", str(stats["Profit factor"]))
        k6.metric("Average trade", f"{stats['Average trade %']:.4f}%")
        k7.metric("Round-trip fee used", f"{stats['Fee assumption (round trip) %']:.2f}%")
        equity_plot = trades[["Entry time","Equity"]].set_index("Entry time")
        st.line_chart(equity_plot, height=260)
        st.subheader("Recent Backtest Trades")
        st.dataframe(trades.tail(30).sort_values("Entry time", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button("Download all backtest trades (CSV)",
                           trades.to_csv(index=False).encode("utf-8"),
                           file_name="bitcoin_ai_backtest_trades.csv",
                           mime="text/csv")
    except Exception as e:
        st.error(f"7-year analysis/backtest unavailable: {e}")
        st.info("The history download can take time and Binance may rate-limit public requests. Retry later or choose 4h/1d candles for a lighter backtest.")

st.subheader("BTC Price Chart")
chart_df = candles.set_index("time")[["close"]].rename(columns={"close":"BTC Close"})
st.line_chart(chart_df, height=320)

with st.expander("Model details & latest candles"):
    st.write(f"Random Forest bullish estimate: {result['rf_prob']*100:.1f}%")
    st.write(f"Second model bullish estimate: {result['xgb_prob']*100:.1f}%")
    st.write(f"Technical score: {result['tech_score']} (range -4 to +4)")
    st.dataframe(result["data"][["time","close","volume","rsi","ema20","ema50","ema200"]].tail(20),
                 use_container_width=True)

st.caption("Data sources: Binance public market data, Coinbase Exchange ticker, CoinGecko public API, Alternative.me Fear & Greed. API availability and rate limits may vary.")
st.caption("Risk warning: Experimental research only, not investment advice. Backtest assumptions simplify real execution; results exclude slippage, funding, spread changes and outages. No automatic orders are placed.")

