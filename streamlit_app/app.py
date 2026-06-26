import sys
from pathlib import Path
from datetime import date

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

MODEL_PATH = ROOT_DIR / "models" / "best_churn_model.joblib"
META_PATH = ROOT_DIR / "models" / "model_metadata.joblib"

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📊", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(META_PATH)
    return model, metadata

model, metadata = load_artifacts()

st.title("📊 Aplikasi Prediksi Churn Pelanggan")
st.write(
    "Aplikasi ini menggunakan model machine learning terbaik dari proyek UAS untuk memprediksi "
    "apakah pelanggan berpotensi churn atau tetap aktif."
)

with st.expander("Informasi model terbaik", expanded=True):
    metrics = metadata["best_metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model", metadata["best_model_id"])
    col2.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1-score", f"{metrics['f1_score']:.3f}")
    st.caption(f"Kategori: {metadata['best_model_category']} | Skenario: {metadata['best_model_scenario']}")

st.subheader("Form Input Data Pelanggan")

input_values = {}
input_columns = metadata["input_columns"]
cat_cols = set(metadata["categorical_columns"])
num_cols = set(metadata["numeric_columns"])
category_values = metadata["category_values"]
numeric_defaults = metadata["numeric_defaults"]
date_defaults = metadata.get("date_defaults", {})

# Split form into groups so it is not too long on one column.
with st.form("prediction_form"):
    st.markdown("**Identitas & Demografi**")
    c1, c2, c3 = st.columns(3)
    with c1:
        input_values["customer_id"] = st.number_input("Customer ID", value=int(numeric_defaults.get("customer_id", 10001)), step=1)
        input_values["gender"] = st.selectbox("Gender", category_values.get("gender", ["Male", "Female", "Other"]))
        input_values["age"] = st.number_input("Age", min_value=0.0, max_value=120.0, value=float(numeric_defaults.get("age", 35.0)))
    with c2:
        input_values["country"] = st.selectbox("Country", category_values.get("country", []))
        input_values["city"] = st.selectbox("City", category_values.get("city", []))
        input_values["device_type"] = st.selectbox("Device Type", category_values.get("device_type", []))
    with c3:
        signup_default = pd.to_datetime(date_defaults.get("signup_date", "2023-01-01")).date()
        last_purchase_default = pd.to_datetime(date_defaults.get("last_purchase_date", "2024-01-01")).date()
        input_values["signup_date"] = st.date_input("Signup Date", value=signup_default)
        input_values["last_purchase_date"] = st.date_input("Last Purchase Date", value=last_purchase_default)
        input_values["acquisition_channel"] = st.selectbox("Acquisition Channel", category_values.get("acquisition_channel", []))

    st.markdown("**Langganan & Aktivitas**")
    c1, c2, c3 = st.columns(3)
    with c1:
        input_values["subscription_type"] = st.selectbox("Subscription Type", category_values.get("subscription_type", []))
        input_values["is_premium_user"] = st.selectbox("Is Premium User", [0, 1], index=int(numeric_defaults.get("is_premium_user", 0)))
        input_values["total_visits"] = st.number_input("Total Visits", min_value=0, value=int(numeric_defaults.get("total_visits", 0)), step=1)
    with c2:
        input_values["avg_session_time"] = st.number_input("Avg Session Time", min_value=0.0, value=float(numeric_defaults.get("avg_session_time", 0.0)))
        input_values["pages_per_session"] = st.number_input("Pages per Session", min_value=0.0, value=float(numeric_defaults.get("pages_per_session", 0.0)))
        input_values["last_3_month_purchase_freq"] = st.number_input("Last 3 Month Purchase Freq", min_value=0, value=int(numeric_defaults.get("last_3_month_purchase_freq", 0)), step=1)
    with c3:
        input_values["email_open_rate"] = st.number_input("Email Open Rate", min_value=0.0, max_value=1.0, value=float(numeric_defaults.get("email_open_rate", 0.0)))
        input_values["email_click_rate"] = st.number_input("Email Click Rate", min_value=0.0, max_value=1.0, value=float(numeric_defaults.get("email_click_rate", 0.0)))
        input_values["marketing_spend_per_user"] = st.number_input("Marketing Spend per User", min_value=0.0, value=float(numeric_defaults.get("marketing_spend_per_user", 0.0)))

    st.markdown("**Transaksi & Layanan**")
    c1, c2, c3 = st.columns(3)
    with c1:
        input_values["total_spent"] = st.number_input("Total Spent", min_value=0.0, value=float(numeric_defaults.get("total_spent", 0.0)))
        input_values["avg_order_value"] = st.number_input("Avg Order Value", min_value=0.0, value=float(numeric_defaults.get("avg_order_value", 0.0)))
        input_values["lifetime_value"] = st.number_input("Lifetime Value", min_value=0.0, value=float(numeric_defaults.get("lifetime_value", 0.0)))
    with c2:
        input_values["discount_used"] = st.selectbox("Discount Used", [0, 1], index=int(numeric_defaults.get("discount_used", 0)))
        coupon_options = category_values.get("coupon_code", ["NEW20", "REF10", "SALE15"])
        input_values["coupon_code"] = st.selectbox("Coupon Code", coupon_options)
        input_values["payment_method"] = st.selectbox("Payment Method", category_values.get("payment_method", []))
    with c3:
        input_values["support_tickets"] = st.number_input("Support Tickets", min_value=0, value=int(numeric_defaults.get("support_tickets", 0)), step=1)
        input_values["refund_requested"] = st.selectbox("Refund Requested", [0, 1], index=int(numeric_defaults.get("refund_requested", 0)))
        input_values["delivery_delay_days"] = st.number_input("Delivery Delay Days", min_value=0, value=int(numeric_defaults.get("delivery_delay_days", 0)), step=1)

    st.markdown("**Kepuasan Pelanggan**")
    c1, c2 = st.columns(2)
    with c1:
        input_values["satisfaction_score"] = st.number_input("Satisfaction Score", min_value=0.0, max_value=10.0, value=float(numeric_defaults.get("satisfaction_score", 5.0)))
    with c2:
        input_values["nps_score"] = st.number_input("NPS Score", min_value=-100, max_value=100, value=int(numeric_defaults.get("nps_score", 0)), step=1)

    submit = st.form_submit_button("Prediksi Churn")

if submit:
    # Ensure the column order matches training input.
    row = {}
    for col in input_columns:
        value = input_values[col]
        if isinstance(value, date):
            value = pd.Timestamp(value).strftime("%Y-%m-%d 00:00:00")
        row[col] = value
    input_df = pd.DataFrame([row], columns=input_columns)

    pred = int(model.predict(input_df)[0])
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_df)[0][1])
    else:
        probability = None

    st.subheader("Hasil Prediksi")
    if pred == 1:
        st.error("Pelanggan diprediksi **CHURN** / berpotensi berhenti menggunakan layanan.")
    else:
        st.success("Pelanggan diprediksi **TETAP AKTIF** / tidak churn.")

    if probability is not None:
        st.metric("Probabilitas Churn", f"{probability:.2%}")

    st.write("Data input yang digunakan:")
    st.dataframe(input_df)
