import streamlit as st
import pandas as pd
import pickle

# ----------------------------
# Load Model
# ----------------------------
model = pickle.load(open("RandomForest.pkl", "rb"))

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="StockVision",
    page_icon="📦",
    layout="wide"
)

# ----------------------------
# Header
# ----------------------------
st.title("📦 StockVision")
st.markdown("### Warehouse Inventory Risk Prediction")
st.write("Fill in the warehouse details below and click **Predict Risk** to estimate the stockout risk.")

st.markdown("---")

# ----------------------------
# Input Section
# ----------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("📦 Inventory Details")

    current_stock = st.number_input(
        "Current Stock",
        min_value=0,
        value=100,
        help="Available inventory in the warehouse."
    )

    daily_demand = st.number_input(
        "Daily Demand",
        min_value=0,
        value=20,
        help="Average number of units sold per day."
    )

    lead_time_days = st.number_input(
        "Lead Time (Days)",
        min_value=0,
        value=5,
        help="Days required for new stock to arrive."
    )

    supplier_reliability_score = st.slider(
        "Supplier Reliability Score",
        0.0,
        1.0,
        0.90,
        help="Higher value means more reliable supplier."
    )

with col2:

    st.subheader("🏪 Warehouse Information")

    store = st.selectbox(
        "Store",
        ["Store 1","Store 2","Store 3","Store 4","Store 5"]
    )

    promotion = st.selectbox(
        "Promotion Running?",
        ["No","Yes"]
    )

    weather = st.selectbox(
        "Weather Impact",
        ["Low","Medium","High"]
    )

    day = st.number_input(
        "Day",
        1,
        31,
        1
    )

    month = st.number_input(
        "Month",
        1,
        12,
        1
    )

    year = st.number_input(
        "Year",
        2024,
        2035,
        2025
    )

st.markdown("---")

# ----------------------------
# Convert to Encoded Values
# ----------------------------

store_dict = {
    "Store 1":0,
    "Store 2":1,
    "Store 3":2,
    "Store 4":3,
    "Store 5":4
}

promotion = 1 if promotion=="Yes" else 0

weather_dict = {
    "Low":0,
    "Medium":1,
    "High":2
}

store = store_dict[store]
weather = weather_dict[weather]

# ----------------------------
# Predict Button
# ----------------------------

if st.button("🔍 Predict Risk", use_container_width=True):

    input_data = pd.DataFrame([[
        store,
        current_stock,
        daily_demand,
        lead_time_days,
        supplier_reliability_score,
        promotion,
        weather,
        day,
        month,
        year
    ]], columns=[
        "store_id",
        "current_stock",
        "daily_demand",
        "lead_time_days",
        "supplier_reliability_score",
        "promotion_active",
        "weather_impact",
        "day",
        "month",
        "year"
    ])

    prediction = model.predict(input_data)

    st.markdown("---")

    if prediction[0] == 1:
        st.error("⚠️ **High Stockout Risk**")
    else:
        st.success("✅ **Low Stockout Risk**")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)
        confidence = probability.max() * 100

        st.metric("Prediction Confidence", f"{confidence:.2f}%")