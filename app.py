import streamlit as st
import requests
import pandas as pd

# પેજનું ટાઈટલ અને લેઆઉટ
st.set_page_config(page_title="Bitcoin Dashboard", layout="centered")

# ડાર્ક થીમમાં લખાણ સફેદ દેખાય તે માટે નવો CSS
st.markdown("""
<style>
/* આખા પેજનો બેકગ્રાઉન્ડ અને લખાણનો રંગ સેટ કરવા માટે */
.stApp {
    background-color: #0E1117; 
    color: #FFFFFF; 
}

/* કાર્ડની ડિઝાઇન */
.card { 
    background-color: #1E2329; 
    padding: 15px; 
    border-radius: 10px; 
    text-align: center; 
    flex: 1; 
    border: 1px solid #2D333B;
}

/* કાર્ડમાં લખાણના રંગ */
.label { color: #A0AAB5; font-size: 14px; font-weight: 500; }
.value { font-size: 18px; font-weight: bold; margin-top: 5px; }

/* રંગો */
.red { color: #EF4444; } 
.green { color: #10B981; } 
.gold { color: #F7931A; } /* બિટકોઈન કલર */
.gray { color: #9CA3AF; }

.row { display: flex; justify-content: space-between; gap: 10px; margin-top: 10px; }

/* Streamlit ના ડિફોલ્ટ મેટ્રિક (Total trades, Win rate વગેરે) નો રંગ સફેદ કરવા માટે */
div[data-testid="stMetricValue"] > div {
    color: #FFFFFF !important;
    font-size: 2rem !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #A0AAB5 !important;
    font-size: 1rem !important;
}
</style>
""", unsafe_allow_html=True)

def card(label, value, color):
    return f'<div class="card"><div class="label">{label}</div><div class="value {color}">{value}</div></div>'

def fmt(v):
    try: return f"{float(v):,.2f}"
    except: return "--"

# 🔴 અહીં તમારી નવી API કી પેસ્ટ કરો
API_KEY = "4c470e5fed854bbaa4b4c3a38a11499e"

@st.cache_data(ttl=120)  # 2 મિનિટ કેશ
def fetch_btc_data():
    url = f"https://api.twelvedata.com/time_series?symbol=BTC/USD&interval=5min&outputsize=30&apikey={API_KEY}"
    try:
        res = requests.get(url, timeout=10).json()
        if "values" not in res:
            return None, f"API Error: {res.get('message', 'Limit Exceeded')}"

        values = res["values"][::-1]
        current_price = float(values[-1]["close"])
        sma_20 = sum([float(x["close"]) for x in values[-20:]]) / 20
        trend = "BULL" if current_price > sma_20 else "BEAR"
        chart_df = pd.DataFrame({"Price": [float(x["close"]) for x in values]})

        return {"price": current_price, "trend": trend, "chart_df": chart_df}, None
    except Exception as e:
        return None, str(e)

st.title("₿ Bitcoin Trading Dashboard")

btc_data, err = fetch_btc_data()

if err:
    st.error(err)
elif btc_data:
    price = btc_data["price"]
    trend = btc_data["trend"]

    # Bitcoin વધુ volatile છે -> મોટા % વાપરો (1% અને 2%)
    if trend == "BULL":
        entry = price
        sl  = entry * 0.990      # -1.0%
        tp1 = entry * 1.010      # +1.0%
        tp2 = entry * 1.020      # +2.0%
        color = "green"
    else:
        entry = price
        sl  = entry * 1.010      # +1.0%
        tp1 = entry * 0.990      # -1.0%
        tp2 = entry * 0.980      # -2.0%
        color = "red"

    # ટ્રેન્ડ અને સોર્સ
    st.markdown(
        f'<div class="row">{card("Trend", trend, color)}{card("Source", "TwelveData", "gray")}</div>',
        unsafe_allow_html=True
    )
    
    # એન્ટ્રી, એસએલ, ટીપી
    st.markdown(
        f'<div class="row">{card("ENTRY", fmt(entry), "gold")}'
        f'{card("SL", fmt(sl), "red")}'
        f'{card("TP1", fmt(tp1), "green")}'
        f'{card("TP2", fmt(tp2), "green")}</div>',
        unsafe_allow_html=True
    )
    
    st.markdown("<br>", unsafe_allow_html=True) # થોડી જગ્યા માટે
    
    # વર્તમાન ભાવ (સફેદ રંગમાં દેખાશે)
    st.metric("વર્તમાન ભાવ (BTC/USD)", f"${fmt(price)}")
    
    # ચાર્ટ (બિટકોઈન કલરમાં)
    st.line_chart(btc_data["chart_df"], height=300, color="#F7931A")

# રિફ્રેશ બટન
if st.button("🔄 રિફ્રેશ કરો"):
    st.cache_data.clear()
    st.rerun()
