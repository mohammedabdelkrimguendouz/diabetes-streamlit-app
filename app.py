import streamlit as st
import numpy as np
import joblib

# =========================
# Page Config (important)
# =========================
st.set_page_config(
    page_title="Diabetes AI System",
    page_icon="🩺",
    layout="wide"
)

# =========================
# Load Model
# =========================
model = joblib.load("model_diabetes.pkl")
scaler = joblib.load("scaler_diabetes.pkl")

# =========================
# Header
# =========================
st.markdown("""
    <h1 style='text-align: center; color: #2E86C1;'>
    🩺 Diabetes Prediction System
    </h1>
""", unsafe_allow_html=True)

st.markdown("""
    <p style='text-align: center; color: gray; font-size:18px;'>
    AI-powered medical decision support system
    </p>
""", unsafe_allow_html=True)

st.divider()

# =========================
# Sidebar Inputs
# =========================
st.sidebar.header("📋 Patient Information")

pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 1)
glucose = st.sidebar.number_input("Glucose", 0, 200, 100)
blood_pressure = st.sidebar.number_input("Blood Pressure", 0, 150, 70)
skin_thickness = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.number_input("Insulin", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
age = st.sidebar.number_input("Age", 1, 120, 30)

# =========================
# Main Button
# =========================
col1, col2, col3 = st.columns([1,2,1])

with col2:
    predict_btn = st.button("🔍 Predict Diabetes", use_container_width=True)

# =========================
# Prediction Logic
# =========================
if predict_btn:

    data = np.array([[pregnancies, glucose, blood_pressure,
                      skin_thickness, insulin, bmi, dpf, age]])

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]

    # Probability (important for professionalism)
    try:
        prob = model.predict_proba(data_scaled)[0][1]
    except:
        prob = None

    st.divider()

    # =========================
    # Result UI
    # =========================
    if prediction == 1:

        st.markdown("""
        <div style="
            padding:20px;
            border-radius:15px;
            background-color:#ff4b4b;
            color:white;
            text-align:center;
            font-size:22px;">
            ⚠️ High Risk: Patient is DIABETIC
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div style="
            padding:20px;
            border-radius:15px;
            background-color:#2ecc71;
            color:white;
            text-align:center;
            font-size:22px;">
            ✅ Low Risk: Patient is NOT Diabetic
        </div>
        """, unsafe_allow_html=True)

    # =========================
    # Probability Card
    # =========================
    if prob is not None:
        st.markdown("### 📊 Prediction Confidence")

        st.progress(float(prob))

        st.write(f"Probability of Diabetes: **{prob:.2f}**")

# =========================
# Footer
# =========================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with Streamlit + Machine Learning</p>",
    unsafe_allow_html=True
)