import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import plotly.graph_objects as go
import datetime

# -----------------------------------------------
# 🎨 Streamlit Page Config
# -----------------------------------------------
st.set_page_config(page_title="📈 Stock Trend Predictor", layout="wide", page_icon="📊")

st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .css-18e3th9 {
        background-color: #0E1117 !important;
        color: white !important;
    }
    .stButton button {
        background-color: #238636;
        color: white;
        border-radius: 10px;
        font-size: 16px;
        padding: 8px 20px;
    }
    .stButton button:hover {
        background-color: #2ea043;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------
# 🧩 App Title
# -----------------------------------------------
st.title("📊 AI-Based Stock Price & Trend Prediction")
st.markdown("Enter an Indian or Global stock symbol (e.g., **TCS.NS**, **INFY.NS**, **AAPL**, **TSLA**)")

# -----------------------------------------------
# 🧠 User Input
# -----------------------------------------------
col1, col2, col3 = st.columns(3)
with col1:
    stock_symbol = st.text_input("Enter Stock Symbol", value="TCS.NS")
with col2:
    start_date = st.date_input("Start Date", datetime.date(2018, 1, 1))
with col3:
    end_date = st.date_input("End Date", datetime.date.today())

# -----------------------------------------------
# 🚀 Fetch Data
# -----------------------------------------------
if st.button("Predict Trend"):
    with st.spinner("Fetching stock data and training model... ⏳"):
        data = yf.download(stock_symbol, start=start_date, end=end_date)
        
        if data.empty:
            st.error("⚠️ No data found! Please try with a valid symbol like TCS.NS or RELIANCE.NS.")
        else:
            st.success(f"✅ Data loaded successfully for {stock_symbol}")

            # Show data preview
            st.subheader("📜 Stock Data Overview")
            st.dataframe(data.tail(10))

            # Preprocessing
            data_close = data[['Close']]
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data_close)

            # Create sequences
            def create_dataset(dataset, time_step=60):
                X, y = [], []
                for i in range(time_step, len(dataset)):
                    X.append(dataset[i-time_step:i, 0])
                    y.append(dataset[i, 0])
                return np.array(X), np.array(y)

            time_step = 60
            train_size = int(len(scaled_data) * 0.8)
            train_data = scaled_data[:train_size]
            test_data = scaled_data[train_size:]

            X_train, y_train = create_dataset(train_data, time_step)
            X_test, y_test = create_dataset(test_data, time_step)

            X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

            # Build LSTM Model
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
                LSTM(50, return_sequences=False),
                Dense(25),
                Dense(1)
            ])
            model.compile(optimizer='adam', loss='mean_squared_error')
            model.fit(X_train, y_train, batch_size=32, epochs=5, verbose=0)

            # Predictions
            predictions = model.predict(X_test)
            predictions = scaler.inverse_transform(predictions)
            real_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

            # Plot Actual vs Predicted
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=real_prices.flatten(), mode='lines', name='Actual Price', line=dict(color='cyan')))
            fig.add_trace(go.Scatter(y=predictions.flatten(), mode='lines', name='Predicted Price', line=dict(color='orange')))
            fig.update_layout(title=f"{stock_symbol} Stock Price Prediction", template='plotly_dark', xaxis_title="Days", yaxis_title="Price (₹)")
            st.plotly_chart(fig, use_container_width=True)

            # Predict next-day price
            last_60_days = scaled_data[-60:]
            next_input = last_60_days.reshape(1, last_60_days.shape[0], 1)
            next_day_scaled_pred = model.predict(next_input)
            next_day_price = scaler.inverse_transform(next_day_scaled_pred)[0][0]

            st.subheader("📅 Next Day Price Prediction")
            st.markdown(f"**Predicted Closing Price for {stock_symbol}: ₹{next_day_price:.2f}**")

            # Trend detection
            trend = "📈 UPWARD" if predictions[-1] > real_prices[-1] else "📉 DOWNWARD"
            st.subheader("📊 Trend Analysis")
            st.markdown(f"**Predicted Trend:** {trend}")

            st.success("✅ Prediction Complete!")

