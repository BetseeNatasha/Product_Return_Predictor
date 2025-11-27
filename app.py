import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="Product Return Predictor", layout="wide")

# === 1. LOAD MODELS & ARTIFACTS ===
@st.cache_resource
def load_all_artifacts():
    model = pickle.load(open("best_model.pkl", "rb"))
    feature_names = pickle.load(open("feature_names.pkl", "rb"))
    label_encoders = pickle.load(open("label_encoders.pkl", "rb"))
    scaler = pickle.load(open("feature_scaler.pkl", "rb"))
    try:
        model_info = pickle.load(open("model_info.pkl", "rb"))
    except:
        model_info = None
    return model, feature_names, label_encoders, scaler, model_info

model, feature_names, label_encoders, scaler, model_info = load_all_artifacts()

# === 2. SIDEBAR ===
st.sidebar.title("⚙️ Options")
task = st.sidebar.radio("Go to:", ["Single Prediction", "Batch Prediction", "Dashboard"])

st.sidebar.markdown("---")
if model_info:
    st.sidebar.metric("Model", model_info['model_name'])
    st.sidebar.metric("Test Accuracy", f"{model_info['accuracy']*100:.1f}%")
    st.sidebar.metric("F1-Score", f"{model_info['f1_score']:.3f}")
    st.sidebar.caption(f"Orders analyzed: {model_info['total_orders']}")

# === 3. MANUAL INPUT FORM ===
def manual_input_form():
    st.header("🛒 Single Order Return Prediction")
    cols = st.columns(2)
    input_dict = {}

    # Quick mapping from your features
    input_dict['Final Quantity'] = cols[0].number_input("Final Quantity", min_value=1, step=1, value=1)
    input_dict['Total Revenue'] = cols[1].number_input("Total Revenue", value=100.00)
    input_dict['Refund Amount'] = cols[0].number_input("Refund Amount", value=0.0)
    input_dict['Discount Amount'] = cols[1].number_input("Discount Amount", value=0.0)
    input_dict['Final Revenue'] = cols[0].number_input("Final Revenue", value=100.00)
    input_dict['Sales Tax'] = cols[1].number_input("Sales Tax", value=5.0)
    input_dict['Day of Week'] = cols[0].selectbox("Day of Week (Mon=0)", list(range(7)), index=0)
    input_dict['Month'] = cols[1].selectbox("Month", list(range(1,13)), index=0)
    input_dict['DayOfMonth'] = cols[0].slider("Day of Month", min_value=1, max_value=31, value=1)
    input_dict['Has Refund'] = int(cols[1].selectbox("Has Refund", [0, 1], index=0, format_func=lambda x: "No" if x==0 else "Yes"))
    input_dict['Has Item Return'] = int(cols[0].selectbox("Has Item Return", [0, 1], index=0, format_func=lambda x: "No" if x==0 else "Yes"))
    input_dict['Revenue Retention'] = cols[1].number_input("Revenue Retention", min_value=0.0, max_value=1.0, value=1.0)
    input_dict['Discount Ratio'] = cols[0].number_input("Discount Ratio", min_value=0.0, max_value=1.0, value=0.0)
    input_dict['Refund Ratio'] = cols[1].number_input("Refund Ratio", min_value=0.0, max_value=1.0, value=0.0)
    input_dict['Tax Ratio'] = cols[0].number_input("Tax Ratio", min_value=0.0, max_value=1.0, value=0.05)
    input_dict['Return Rate by Item'] = cols[1].number_input("Return Rate by Item", min_value=0.0, max_value=1.0, value=0.0)
    input_dict['Revenue per Item'] = cols[0].number_input("Revenue per Item", min_value=0.0, value=100.0)
    input_dict['Category_encoded'] = int(cols[1].number_input("Category Encoded", min_value=0, value=0)) # Map using encoder if possible
    input_dict['Version_encoded'] = int(cols[0].number_input("Version Encoded", min_value=0, value=0)) # Map using encoder if possible
    input_dict['Purchased Item Count'] = cols[1].number_input("Purchased Item Count", min_value=1, step=1, value=1)

    # Prediction
    if st.button("Predict Return Risk"):
        # Convert to DataFrame
        X_df = pd.DataFrame([input_dict])[feature_names]
        X_scaled = scaler.transform(X_df)
        y_pred = model.predict(X_scaled)[0]
        y_pred_proba = model.predict_proba(X_scaled)[0,1]
        result = "🚨 Likely to be RETURNED" if y_pred else "✅ Likely NOT to be returned"
        st.subheader(result)
        st.metric("Return Probability", f"{y_pred_proba*100:.1f} %")
        st.info('Interpreted by trained model using real ecommerce data.')

# === 4. BATCH CSV/EXCEL UPLOAD ===
def batch_prediction():
    st.header("📁 Batch Prediction")
    uploaded = st.file_uploader("Upload CSV or Excel file with the required features.", type=['csv', 'xlsx'])
    if uploaded:
        df = pd.read_csv(uploaded) if uploaded.name.endswith('.csv') else pd.read_excel(uploaded)
        st.write("Data Preview:", df.head())
        # Confirm columns exist
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
            return
        # Transform, Predict
        X_data = scaler.transform(df[feature_names])
        pred_proba = model.predict_proba(X_data)[:,1]
        pred = model.predict(X_data)
        df['Return Probability'] = pred_proba
        df['Predicted Returned'] = ["Yes" if p else "No" for p in pred]
        st.write("Results sample:", df.head())
        st.download_button("Download Results as CSV", df.to_csv(index=False), "predicted_returns.csv")
        st.success("Batch prediction complete!")

# === 5. DASHBOARD (Statistics, Visuals, Info) ===
def dashboard():
    st.title("📈 Model & Dataset Dashboard")
    if model_info:
        st.write("**Model Details:**")
        st.json(model_info)
    st.write("**Feature List:**")
    st.write(feature_names)
    st.write("**Sample Encoders:**")
    st.write(label_encoders)
    st.info("For full analytics, join this with your transaction/returns data for more dashboards!")

# === 6. Main Navigation ===
if task == "Single Prediction":
    manual_input_form()
elif task == "Batch Prediction":
    batch_prediction()
else:
    dashboard()
