import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(page_title="AI Inventory Optimization", layout="wide")

st.title("📦 AI-Driven Inventory Optimization Dashboard")
st.write("Upload your sales data to forecast demand and get reorder recommendations.")

# --- Upload file ---
uploaded_file = st.file_uploader("Upload a CSV file (with Date, Product, Units_Sold)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("sales_data.csv")

# --- Data cleaning ---
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
st.subheader("Sales Data Preview")
st.dataframe(df.head())

# --- Forecasting (Simple Linear Regression) ---
df['Day'] = (df['Date'] - df['Date'].min()).dt.days
X = df[['Day']]
y = df['Units_Sold']

model = LinearRegression()
model.fit(X, y)

# Predict next 7 days
future_days = np.arange(df['Day'].max() + 1, df['Day'].max() + 8).reshape(-1, 1)
predictions = model.predict(future_days)

future_dates = pd.date_range(df['Date'].max() + pd.Timedelta(days=1), periods=7)
forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted_Sales': predictions})

# --- Plot forecast ---
st.subheader("🔮 Forecasted Demand (Next 7 Days)")
fig = px.line(df, x='Date', y='Units_Sold', title="Historical Sales")
fig.add_scatter(x=forecast_df['Date'], y=forecast_df['Predicted_Sales'], mode='lines+markers', name='Forecast')
st.plotly_chart(fig, use_container_width=True)

# --- Inventory Logic ---
avg_sales = df['Units_Sold'].mean()
stdev_sales = df['Units_Sold'].std()

lead_time = st.number_input("Average Lead Time (in days)", min_value=1, value=5)
service_factor = 1.65  # ~95% service level

# Safety Stock and Reorder Point
safety_stock = service_factor * stdev_sales * np.sqrt(lead_time)
reorder_point = avg_sales * lead_time + safety_stock

st.subheader("📊 Inventory Recommendations")
st.write(f"**Average Daily Sales:** {avg_sales:.2f}")
st.write(f"**Safety Stock:** {safety_stock:.2f}")
st.write(f"**Reorder Point (ROP):** {reorder_point:.2f}")

# --- Visualization ---
st.subheader("📉 Stock Level Guidance")
thresholds = pd.DataFrame({
    'Metric': ['Average Daily Demand', 'Safety Stock', 'Reorder Point'],
    'Units': [avg_sales, safety_stock, reorder_point]
})
st.bar_chart(thresholds.set_index('Metric'))

# --- Download Forecast ---
csv = forecast_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Forecast Data",
    data=csv,
    file_name='forecast.csv',
    mime='text/csv'
)
