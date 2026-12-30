
import pandas as pd
import requests
import streamlit as st
from xgboost import XGBRegressor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# -------------------------------
# 1. Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Smart Crop Yield Prediction",
    page_icon="🌱",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

st.title("🌱 Smart Crop Yield Prediction")
st.write(
    "Estimate crop yield using XGBoost and BiLSTM models."
)

# -------------------------------
# 2. Load Trained Model and Dataset
# -------------------------------
@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model(str(BASE_DIR / "xgboost_crop_yield.json"))
    return model


@st.cache_data
def load_dataset():
    return pd.read_csv(BASE_DIR / "data/smart-crop-yield-cleaned.csv")


model = load_model()
df = load_dataset()

# -------------------------------
# 3. Get Categories from Dataset
# -------------------------------
crop_options = sorted(df["Crop"].dropna().unique().tolist())
region_options = sorted(df["Region"].dropna().unique().tolist())
soil_options = sorted(df["Soil_Type"].dropna().unique().tolist())
irrigation_options = sorted(
    df["Irrigation"].dropna().unique().tolist()
)
previous_crop_options = sorted(
    df["Previous_Crop"].dropna().unique().tolist()
)

# -------------------------------
# 4. Crop Input Form
# -------------------------------
st.header("🌾 Crop Yield Prediction")
st.subheader("Enter Field Conditions")

with st.form("crop_prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        crop = st.selectbox("Crop", crop_options)
        region = st.selectbox("Region", region_options)
        soil_type = st.selectbox("Soil Type", soil_options)
        previous_crop = st.selectbox(
            "Previous Crop",
            previous_crop_options
        )

    with col2:
        soil_ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=800.0,
            step=10.0
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=25.0,
            step=0.5
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=1.0
        )

    with col3:
        fertilizer = st.number_input(
            "Fertilizer Used (kg)",
            min_value=0.0,
            value=100.0,
            step=1.0
        )

        irrigation = st.selectbox(
            "Irrigation Method",
            irrigation_options
        )

        pesticides = st.number_input(
            "Pesticides Used (kg)",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

        planting_density = st.number_input(
            "Planting Density",
            min_value=0.0,
            value=20.0,
            step=1.0
        )

    submitted = st.form_submit_button(
        "🌾 Predict Yield",
        use_container_width=True
    )

# -------------------------------
# 5. Predict Crop Yield using FastAPI
# -------------------------------
if submitted:
    payload = {
        "crop": crop,
        "region": region,
        "soil_type": soil_type,
        "soil_ph": soil_ph,
        "rainfall": rainfall,
        "temperature": temperature,
        "humidity": humidity,
        "fertilizer": fertilizer,
        "irrigation": irrigation,
        "pesticides": pesticides,
        "planting_density": planting_density,
        "previous_crop": previous_crop
    }

    try:
        with st.spinner("Predicting crop yield..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            results = response.json()

        st.divider()
        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="XGBoost Predicted Yield",
                value=(
                    f'{results["xgboost_predicted_yield"]:.2f}'
                )
            )

        with col2:
            st.metric(
                label="BiLSTM Predicted Yield",
                value=(
                    f'{results["bilstm_predicted_yield"]:.2f}'
                )
            )

        st.caption(
            "These are model estimates based on your dataset, "
            "not guaranteed real-world harvest results."
        )

    except requests.exceptions.RequestException as error:
        st.error(
            "Could not connect to FastAPI. "
            "Make sure the API server is running at "
            "http://127.0.0.1:8000."
        )
        st.caption(f"Technical details: {error}")

    except (KeyError, ValueError) as error:
        st.error("The prediction API returned an unexpected response.")
        st.caption(f"Technical details: {error}")

