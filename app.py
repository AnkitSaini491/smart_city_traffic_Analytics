
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from datetime import datetime, timedelta

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Smart City Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Smart City Traffic Analytics")
st.caption("AI-powered Traffic Monitoring & Prediction Dashboard")

# -----------------------------
# GENERATE SAMPLE DATA
# -----------------------------
@st.cache_data
def generate_data():
    np.random.seed(42)

    roads = [
        "Central Avenue",
        "Market Road",
        "Station Road",
        "Ring Road",
        "University Road"
    ]

    dates = pd.date_range(
        end=datetime.now(),
        periods=45 * 24,
        freq="h"
    )

    data = []

    for date in dates:
        for road in roads:
            hour = date.hour

            base = 100
            if 8 <= hour <= 10 or 17 <= hour <= 20:
                base = 300
            elif 11 <= hour <= 16:
                base = 180

            vehicles = max(
                10,
                int(np.random.normal(base, 35))
            )

            speed = max(
                5,
                60 - vehicles * 0.08 + np.random.normal(0, 5)
            )

            data.append([
                date, road, vehicles, speed
            ])

    return pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "road",
            "vehicle_count",
            "avg_speed_kmph"
        ]
    )


df = generate_data()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Dashboard Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload Traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        uploaded = pd.read_csv(uploaded_file)
        required = {
            "timestamp", "road",
            "vehicle_count", "avg_speed_kmph"
        }

        if required.issubset(uploaded.columns):
            uploaded["timestamp"] = pd.to_datetime(
                uploaded["timestamp"]
            )
            df = uploaded
            st.sidebar.success("CSV uploaded successfully!")
        else:
            st.sidebar.error(
                "CSV needs timestamp, road, vehicle_count, avg_speed_kmph"
            )
    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")

roads = ["All Roads"] + sorted(df["road"].unique().tolist())

selected_road = st.sidebar.selectbox(
    "Select Road",
    roads
)

if selected_road != "All Roads":
    filtered = df[df["road"] == selected_road].copy()
else:
    filtered = df.copy()

# -----------------------------
# DATA PREPARATION
# -----------------------------
filtered["timestamp"] = pd.to_datetime(
    filtered["timestamp"]
)

filtered = filtered.sort_values("timestamp")

latest_time = filtered["timestamp"].max()
last_24h = filtered[
    filtered["timestamp"] >= latest_time - timedelta(hours=24)
]

total_vehicles = int(last_24h["vehicle_count"].sum())
avg_speed = last_24h["avg_speed_kmph"].mean()
avg_traffic = last_24h["vehicle_count"].mean()

congestion = (
    "High" if avg_speed < 25
    else "Medium" if avg_speed < 40
    else "Low"
)

# -----------------------------
# KPI METRICS
# -----------------------------
st.subheader("📊 Traffic Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Vehicles (Last 24h)", f"{total_vehicles:,}")
c2.metric("Average Speed", f"{avg_speed:.1f} km/h")
c3.metric("Hourly Avg. Volume", f"{avg_traffic:.0f}")
c4.metric("Congestion Level", congestion)

st.divider()

# -----------------------------
# TRAFFIC VOLUME CHART
# -----------------------------
st.subheader("📈 Traffic Volume Analysis")

hourly = (
    filtered.groupby(filtered["timestamp"].dt.hour)
    ["vehicle_count"].mean()
    .reset_index()
)

hourly.columns = ["Hour", "Vehicles"]

fig = px.bar(
    hourly,
    x="Hour",
    y="Vehicles",
    title="Average Traffic by Hour",
    color="Vehicles",
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# ROAD-WISE ANALYSIS
# -----------------------------
st.subheader("🛣️ Road-wise Traffic Analysis")

road_data = (
    df.groupby("road")["vehicle_count"]
    .mean()
    .reset_index()
)

fig2 = px.bar(
    road_data,
    x="road",
    y="vehicle_count",
    color="vehicle_count",
    title="Average Vehicles by Road",
    template="plotly_dark"
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# SPEED ANALYSIS
# -----------------------------
st.subheader("🚗 Average Vehicle Speed")

speed_data = (
    filtered.groupby("road")["avg_speed_kmph"]
    .mean()
    .reset_index()
)

fig3 = px.bar(
    speed_data,
    x="road",
    y="avg_speed_kmph",
    color="avg_speed_kmph",
    template="plotly_dark"
)

st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------
st.subheader("🤖 AI Traffic Prediction")

ml_data = df.copy()

ml_data["hour"] = ml_data["timestamp"].dt.hour
ml_data["day"] = ml_data["timestamp"].dt.dayofweek

road_codes = {
    road: i for i, road in enumerate(
        ml_data["road"].unique()
    )
}

ml_data["road_code"] = ml_data["road"].map(road_codes)

X = ml_data[["hour", "day", "road_code"]]
y = ml_data["vehicle_count"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Predict next 6 hours
future = []

for i in range(1, 7):
    future_time = latest_time + timedelta(hours=i)

    for road, code in road_codes.items():
        prediction = model.predict(
            pd.DataFrame([{
                "hour": future_time.hour,
                "day": future_time.dayofweek,
                "road_code": code
            }])
        )[0]

        future.append({
            "timestamp": future_time,
            "road": road,
            "predicted_vehicles": round(prediction)
        })

forecast = pd.DataFrame(future)

if selected_road != "All Roads":
    forecast = forecast[
        forecast["road"] == selected_road
    ]

fig4 = px.line(
    forecast,
    x="timestamp",
    y="predicted_vehicles",
    color="road",
    markers=True,
    title="Next 6 Hours Traffic Forecast",
    template="plotly_dark"
)

st.plotly_chart(fig4, use_container_width=True)

# -----------------------------
# RECOMMENDATIONS
# -----------------------------
st.subheader("💡 Smart Traffic Recommendations")

if avg_speed < 25:
    st.error("High congestion detected. Consider alternate routes.")
elif avg_speed < 40:
    st.warning("Moderate traffic. Monitor road conditions.")
else:
    st.success("Traffic is flowing smoothly.")

peak_hour = int(hourly.loc[hourly["Vehicles"].idxmax(), "Hour"])

st.info(
    f"Peak traffic hour: {peak_hour}:00. "
    "Consider traffic management during this period."
)

# -----------------------------
# DATA TABLE
# -----------------------------
with st.expander("View Traffic Dataset"):
    st.dataframe(filtered, use_container_width=True)

# -----------------------------
# DOWNLOAD REPORT
# -----------------------------
csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "📥 Download Traffic Report",
    data=csv,
    file_name="traffic_report.csv",
    mime="text/csv"
)

st.caption(
    "Smart City Traffic Analytics | Demo project using simulated traffic data"
)

