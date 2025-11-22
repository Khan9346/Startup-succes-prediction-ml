import pickle
import streamlit as st
import numpy as np
import requests 
import plotly.graph_objects as go

# -------- Currency Conversion Function --------
def convert_to_usd(amount, from_currency):
    if from_currency == 'USD':
        return amount 
    try:
        url = f"https://v6.exchangerate-api.com/v6/f224d86468d6e4c372c96dba/latest/{from_currency}"
        response = requests.get(url)
        data = response.json()
        rate = data['conversion_rates']['USD']
        return amount * rate
    except Exception as e:
        st.error(f"Error fetching exchange rate: {e}")
        return None

# Load the model
model = pickle.load(open("Startup_Prediction_Classifier.pkl", "rb"))

# Streamlit config
st.set_page_config(
    page_title="Startup Success Predictor",
    layout="wide",
    page_icon="🚀"
)

# Title
st.title("🚀 Startup Success Predictor")
st.caption("Predict whether a startup will be Acquired or Closed ")

# Helper for Yes/No
def yesno(val): return 1 if val == "Yes" else 0

# --------- SECTION 1: Funding & Timeline ---------
st.subheader("📊 Funding & Timeline")
col1, col2 = st.columns(2)
with col1:
    age_first_funding_year = st.number_input("Age at First Funding Year", min_value=0)
    funding_rounds = st.number_input("Funding Rounds", min_value=0)
    currency = st.selectbox("Funding Currency", ['USD', 'INR', 'EUR', 'GBP', 'JPY'])
with col2:
    age_last_funding_year = st.number_input("Age at Last Funding Year", min_value=0)
    milestones = st.number_input("Milestones Achieved", min_value=0)
    funding_input = st.number_input("Total Funding Amount", min_value=0.0)

# Show converted USD
if funding_input > 0:
    converted = convert_to_usd(funding_input, currency)
    if converted is not None:
        st.info(f"💵 Converted Amount in USD: ${converted:,.2f}")

# --------- SECTION 2: Team & Company Stats ---------
st.subheader("👥 Team & Company Stats")
col3, col4 = st.columns(2)
with col3:
    relationships = st.number_input("Number of Relationships", min_value=0)
with col4:    
    is_top500 = st.selectbox("Top 500 Startup?", ["Yes", "No"])

# --------- SECTION 3: Investment History ---------
st.subheader("💰 Investment History")
col5, col6 = st.columns(2)
with col5:
    has_VC = st.selectbox("Has VC Funding?", ["Yes", "No"])
    has_roundA = st.selectbox("Has Series A?", ["Yes", "No"])
    has_roundC = st.selectbox("Has Series C?", ["Yes", "No"])
with col6:
    has_angel = st.selectbox("Has Angel Investor?", ["Yes", "No"])
    has_roundB = st.selectbox("Has Series B?", ["Yes", "No"])
    has_roundD = st.selectbox("Has Series D?", ["Yes", "No"])

# --------- PREDICT ---------
st.markdown("---")
if st.button("🔍 Predict Startup Outcome"):
    funding_total_usd = convert_to_usd(funding_input, currency)
    input_data = [
        age_first_funding_year, age_last_funding_year, relationships,
        funding_rounds, funding_total_usd, milestones,
        yesno(has_VC), yesno(has_angel),
        yesno(has_roundA), yesno(has_roundB), yesno(has_roundC),
        yesno(has_roundD), yesno(is_top500)
    ]

    prediction = model.predict([input_data])[0]
    probs = model.predict_proba([input_data])[0]

    # Interactive Gauge for confidence
    label_index = list(model.classes_).index(prediction)
    gauge_value = probs[label_index] * 100

    st.subheader(f"🎯 Predicted Outcome: {prediction}")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=gauge_value,
        number={'suffix': "%"},
        delta={'reference': 50, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        title={'text': f"{prediction} Confidence"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#2196F3"},
            'steps': [
                {'range': [0, 50], 'color': "#f44336"},
                {'range': [50, 80], 'color': "#ff9800"},
                {'range': [80, 100], 'color': "#4CAF50"},
            ]
        }
    ))
    st.plotly_chart(fig, use_container_width=True)

    # Confidence Message
    if gauge_value < 50:
        st.error("🚫 Low chance of success. Startup may close.")
    elif 50 <= gauge_value < 80:
        st.warning("⚠️ Moderate chance of success. Uncertain outcome.")
    else:
        st.success("✅ High chance of acquisition or success.")

    # Show class probabilities interactively
    st.subheader("🔢 Class Probabilities")
    for cls, prob in zip(model.classes_, probs):
        st.progress(int(prob*100))
        st.write(f"{cls}: {prob:.2%}")
