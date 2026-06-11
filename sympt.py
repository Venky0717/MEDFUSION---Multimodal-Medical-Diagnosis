import streamlit as st
import pickle
import numpy as np

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(page_title="MedFusion - Symptoms", layout="centered")

# =====================================
# LOAD MODEL
# =====================================
model = pickle.load(open(r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Symptoms\symptom_model.pkl", "rb"))
encoder = pickle.load(open(r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Symptoms\label_encoder.pkl", "rb"))

symptoms = model.feature_names_in_

# =====================================
# CUSTOM CSS
# =====================================
st.markdown("""
<style>
body {
    background-color: #d8eef7;
}

.title {
    text-align: center;
    color: #0b3c5d;
    font-size: 28px;
    font-weight: bold;
    margin-bottom: 0;
}

.subtitle {
    text-align: center;
    color: #0b3c5d;
    font-size: 16px;
    margin-bottom: 20px;
}

.label {
    color: #0b3c5d;
    font-weight: bold;
    margin-top: 15px;
}

.stButton>button {
    background-color: #0b3c5d;
    color: white;
    width: 100%;
    height: 40px;
    border-radius: 5px;
    font-weight: bold;
}

.prediction-box {
    background-color: #c8f7c5;
    padding: 15px;
    border-radius: 10px;
    margin-top: 15px;
    text-align: center;
    font-size: 18px;
    font-weight: bold;
    color: #0b3c5d;
}

.confidence-arc {
    display: flex;
    justify-content: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# UI START
# =====================================
st.markdown("<div class='title'>SYMPTOMS</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>BASED DIAGNOSIS</div>", unsafe_allow_html=True)

st.markdown("<div class='label'>PATIENT INFORMATION</div>", unsafe_allow_html=True)

name = st.text_input("Name")
age = st.text_input("Age")
gender = st.selectbox("Gender", ["Male", "Female", "Other"])

st.markdown("<div class='label'>ENTER PATIENT SYMPTOMS</div>", unsafe_allow_html=True)

selected_symptoms = st.multiselect("", symptoms)

# =====================================
# PREDICTION
# =====================================
if st.button("PREDICT DISEASE FROM SYMPTOMS"):
    input_data = np.zeros(len(symptoms))
    for symptom in selected_symptoms:
        index = list(symptoms).index(symptom)
        input_data[index] = 1

    prediction = model.predict([input_data])[0]
    probability = np.max(model.predict_proba([input_data])) * 100  # <- this defines 'probability'
    disease = encoder.inverse_transform([prediction])[0]

    # Predicted disease box
    st.markdown(f"<div class='prediction-box'>PREDICTED DISEASE: {disease}</div>", unsafe_allow_html=True)

    # Confidence score arc at bottom center
    confidence = int(probability)
    import math
    radius = 100
    center_x, center_y = 150, 130
    angle = (confidence / 100) * 180
    end_x = center_x + radius * math.cos(math.radians(180 - angle))
    end_y = center_y - radius * math.sin(math.radians(180 - angle))

    arc_html = f"""
    <div class='confidence-arc'>
        <svg width="300" height="150">
            <path d="M50 130 A100 100 0 0 1 {end_x} {end_y}"
                fill="none"
                stroke="#0b3c5d"
                stroke-width="20"
                stroke-linecap="round"/>
            <text x="150" y="110"
                font-size="28"
                text-anchor="middle"
                fill="#0b3c5d">
                {confidence}%
            </text>
        </svg>
    </div>
    """
    st.markdown(arc_html, unsafe_allow_html=True)
