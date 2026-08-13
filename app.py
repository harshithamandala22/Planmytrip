"""Live-style Honeywell Automation India dashboard. Run: streamlit run app.py."""
from datetime import datetime
from zoneinfo import ZoneInfo
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from src.data import download_intraday_data
from src.predict import predict_next_day

REFRESH_SECONDS = 60  # Yahoo Finance supplies minute bars, not tick-level data.
TICKER = "HONAUT.NS"  # Yahoo Finance's NSE suffix; NSE itself displays HONAUT.
CURRENCY_SYMBOL = "₹"
CURRENCY_NAME = "INR"
MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")

st.set_page_config(page_title="Honeywell Next-Day Forecast", page_icon="📈", layout="wide")
st_autorefresh(interval=REFRESH_SECONDS * 1000, key="market_refresh")
st.title("Honeywell Automation India: Next-Trading-Day Forecast")
st.caption("Dashboard refreshes every 60 seconds. Educational use only — not investment advice.")

try:
    # The daily model prediction remains based on completed daily bars. This avoids
    # treating a partially formed live candle as though it were a finished day.
    forecast = predict_next_day(TICKER)
    intraday = download_intraday_data(TICKER)
    latest = float(intraday["Close"].iloc[-1])
    previous = float(intraday["Close"].iloc[-2]) if len(intraday) > 1 else latest
    direction = "UP" if forecast["change"] >= 0 else "DOWN"
    low = forecast["forecast"] - forecast["historical_rmse"]
    high = forecast["forecast"] + forecast["historical_rmse"]

    a, b, c, d = st.columns(4)
    a.metric("Latest intraday price", f"{CURRENCY_SYMBOL}{latest:,.2f}", f"{CURRENCY_SYMBOL}{latest - previous:+,.2f}")
    b.metric("Next-day forecast", f"{CURRENCY_SYMBOL}{forecast['forecast']:,.2f}", f"{forecast['change_pct']:+.2f}% vs last close")
    c.metric("Expected direction", direction)
    d.metric("Historical error range", f"{CURRENCY_SYMBOL}{low:,.2f} – {CURRENCY_SYMBOL}{high:,.2f}")

    st.info(
        f"Forecast model: {forecast['model']}. It uses completed daily data through "
        f"{forecast['as_of'].date()}; the live price chart refreshes separately. "
        f"Last dashboard refresh: {datetime.now(MARKET_TIMEZONE).strftime('%H:%M:%S IST')}."
    )
    if getattr(intraday.index, "tz", None) is not None:
        intraday = intraday.copy()
        intraday.index = intraday.index.tz_convert(MARKET_TIMEZONE)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(intraday.index, intraday["Close"], color="#1f77b4", linewidth=1.6, label="HONAUT intraday price")
    ax.axhline(forecast["forecast"], color="#2ca02c", linestyle="--", label="Next-day forecast")
    ax.set_title("HONAUT intraday price (data availability/delay depends on Yahoo Finance)")
    ax.set_xlabel("Time (IST)"); ax.set_ylabel(CURRENCY_NAME); ax.legend(); fig.autofmt_xdate()
    st.pyplot(fig, use_container_width=True)

    with st.expander("Forecast details and limitations"):
        st.write(f"Latest completed daily close: {CURRENCY_SYMBOL}{forecast['last_close']:,.2f}")
        st.write(f"Historical holdout RMSE: {CURRENCY_SYMBOL}{forecast['historical_rmse']:,.2f}")
        st.write("The range is based on historical RMSE, not a guarantee. Yahoo Finance supplies minute bars that can be delayed or unavailable; it is not a one-second NSE live-price feed.")
except FileNotFoundError as error:
    st.warning(str(error))
    st.code("python train.py --ticker HONAUT.NS --start 2018-01-01")
except Exception as error:
    st.error(f"Could not refresh the dashboard: {error}")
