import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
import plotly.graph_objects as go
import os
# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(page_title="MEDFUSION", layout="wide")
# Try to load banner image if it exists
banner_path = r"C:\Users\krish\OneDrive\Desktop\MEDFUSION_sympt_img\medical.png"

if os.path.exists(banner_path):
    st.image(banner_path, use_container_width=True)
else:
    st.warning("⚠️ Banner image not found")


# =====================================================
# GLOBAL CSS
# =====================================================
st.markdown("""
<style>

hr {display: none;}

.section {
    padding: 10px 5px;
}

/* Titles */
.symptom-title, .symptom-title small {
    color: #0b3c5d !important;
    font-weight: 700;
    text-align: center;
}

.image-title, .image-title small {
    color: #7a1f6a !important;
    font-weight: 700;
    text-align: center;
}

.fusion-title, .fusion-title small {
    color: #1b5e20 !important;
    font-weight: 700;
    text-align: center;
}

/* Patient info label */
.patient-info {
    font-weight: 600;
    margin-bottom: 6px;
}

/* ===== BUTTON FIX (THIS IS THE KEY PART) ===== */
/* Base button style */
<style>

/* Common button styling */
div[data-testid="stButton"] > button {
    width: 100% !important;
    border-radius: 10px !important;
    font-size: 16px;
    font-weight: 700;
    padding: 10px 0px;
    border-width: 2px !important;
}

/* 🔵 Predict from Symptoms */
button[aria-label="symptoms_btn"] {
    background-color: #0b3c5d !important;
    border: 2px solid #ffffff !important;
    color: #ffffff !important;
}

/* 🟣 Predict from Medical Image */
button[aria-label="image_btn"] {
    background-color: #7a1f6a !important;
    border: 2px solid #ffffff !important;
    color: #ffffff !important;
}

/* Hover (optional polish) */
button[aria-label="symptoms_btn"]:hover {
    background-color: #094064 !important;
}

button[aria-label="image_btn"]:hover {
    background-color: #6a1b5d !important;
}

</style>

""", unsafe_allow_html=True)

# =====================================================
# CONFIDENCE GAUGE
# =====================================================
def confidence_gauge(value, color, bg_color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"size": 28}},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "bgcolor": bg_color,
            "borderwidth": 2,
            "bordercolor": color
        }
    ))
    fig.update_layout(
        height=150,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig

# =====================================================
# SESSION STATE
# =====================================================
# =====================================================
# SESSION STATE
# =====================================================
for key in ["sd", "sc", "idd", "ic", "pname", "age", "gender"]:
    if key not in st.session_state:
        st.session_state[key] = ""


# =====================================================
# LOAD MODELS
# =====================================================
symptom_model = pickle.load(open(
    r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Symptoms\symptom_model.pkl", "rb"))
symptom_encoder = pickle.load(open(
    r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Symptoms\label_encoder.pkl", "rb"))

symptoms_list = symptom_model.feature_names_in_

MODEL_CONFIG = {

    "X-ray Radiography (Bone)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\1_xray_bone.h5",
        "classes": ["fracture", "normal"]
    },

    "X-ray (Vertebral)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\2_xray_vertebral.h5",
        "classes": ["Normal", "Scol", "Spond"]
    },

    "X-ray (Osteoarthritis)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\3_xray_osteoarthritis.h5",
        "classes": ["Normal", "Osteoarthritis"]
    },

    "X-ray (Chest)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\4_xray_chest.h5",
        "classes": ["Normal", "Covid-19", "Pneumonia", "Tuberculosis"]
    },

    "Ultrasound (Kidney)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\5_ultrasound_kidney.h5",
        "classes": ["Normal", "Stone"]
    },

    "Skin Diseases": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\6_skin_disease.h5",
        "classes": ["Chickenpox", "Measles", "Monkeypox", "Normal"]
    },

    "Skin Photo (Vitiligo)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\7_skin_vitiligo.h5",
        "classes": ["Healthy Skin", "Vitiligo"]
    },

    "Skin Photo (Psoriasis)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\8_skin_psoriasis.h5",
        "classes": ["Normal Skin", "Psoriasis"]
    },

    "Otoscopic (Ear Diseases)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\9_otoscopic_ear.h5",
        "classes": [
            "Acute Otitis Media",
            "Cerumen Impaction",
            "Chronic Otitis Media",
            "Myringosclerosis",
            "Normal"
        ]
    },

    "OCT (Retinal)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\10_oct_retinal.h5",
        "classes": [
            "Normal",
            "AMD",
            "CNV",
            "CSR",
            "DME",
            "DR",
            "Drusen",
            "MH"
        ]
    },

    "MRI Scan (Brain)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\11_MRI_Brain.h5",
        "classes": ["Normal", "Glioma", "Meningioma", "Pituitary", "Tumor"]
    },

    "Fundus Photography (Eye Diseases)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\12_fundus.h5",
        "classes": ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]
    },

    "Endoscopy (Digestive Tract)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\13_endoscopy.h5",
        "classes": ["AVM", "GERD", "Normal", "Ulcer"]
    },

    "Dermoscopic (Breast)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\14_breast_dermoscopic.h5",
        "classes": ["Benign", "Malignant"]
    },

    "Cystoscopy (Bladder)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\15_cystoscopy_bladder.h5",
        "classes": [
            "1_Muscle_Invasive",
            "1_Non_Muscle_Invasive",
            "2_Muscle_Invasive",
            "2_Non_Muscle_Invasive",
            "3_Muscle_Invasive",
            "3_Non_Muscle_Invasive",
            "4_Muscle_Invasive",
            "4_Non_Muscle_Invasive"
        ]
    },

    "CT Scan (Skull)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\16_CT_Skull.h5",
        "classes": ["Fracture", "Normal"]
    },

    "CT Scan (Lung)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\17_CT_Lung.h5",
        "classes": ["Normal", "Benign", "Malignant"]
    },

    "CT Scan (Liver)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\18_CT_liver.h5",
        "classes": ["Healthy", "Hepatic Steatosis"]
    }
}

# =====================================================
# IMAGE PREPROCESS
# =====================================================
def preprocess(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================
st.sidebar.title("MEDFUSION DIAGNOSIS SYSTEM")

page = st.sidebar.radio(
    "Select Diagnosis Module",
    [
        "Symptoms Based Diagnosis",
        "Medical Images Based Diagnosis",
        "MedFusion Integrated Diagnosis"
    ]
)


# =====================================================
# 🔵 SYMPTOMS BASED DIAGNOSIS
# =====================================================
if page == "Symptoms Based Diagnosis":
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.markdown("<h3 class='symptom-title'>SYMPTOMS<br><small>Based Diagnosis</small></h3>", unsafe_allow_html=True)

    st.markdown("<div class='patient-info'>Patient Information</div>", unsafe_allow_html=True)
    st.session_state.pname = st.text_input(
        "Patient Name", value=st.session_state.pname
    )
    st.session_state.age = st.text_input(
        "Age", value=st.session_state.age
    )
    st.session_state.gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"],
        index=["Male", "Female", "Other"].index(st.session_state.gender)
        if st.session_state.gender in ["Male", "Female", "Other"] else 0
    )

    selected = st.multiselect("Select Symptoms", symptoms_list)

    if st.button("Predict from Symptoms"):
        if selected:
            x = np.zeros(len(symptoms_list))
            for s in selected:
                x[list(symptoms_list).index(s)] = 1

            pred = symptom_model.predict([x])[0]
            prob = np.max(symptom_model.predict_proba([x])) * 100
            disease = symptom_encoder.inverse_transform([pred])[0]

            st.session_state.sd = disease
            st.session_state.sc = prob
        else:
            st.warning("⚠️ Select at least one symptom")

    if st.session_state.sd:
        st.success(f"Disease: {st.session_state.sd}")
        st.plotly_chart(
            confidence_gauge(st.session_state.sc, "#0b3c5d", "#b7dcee"),
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)
# =====================================================
# 🟣 MEDICAL IMAGE BASED DIAGNOSIS
# =====================================================
elif page == "Medical Images Based Diagnosis":
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.markdown("<h3 class='image-title'>MEDICAL IMAGES<br><small>Based Diagnosis</small></h3>", unsafe_allow_html=True)

    img_type = st.selectbox("Select Medical Image Type", MODEL_CONFIG.keys())
    uploaded = st.file_uploader("Upload Medical Image", type=["jpg", "png", "jpeg"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        image = image.resize((300, 300))
        st.image(image)

    if st.button("Predict from Medical Image"):
        if uploaded:
            info = MODEL_CONFIG[img_type]
            model = tf.keras.models.load_model(info["path"])
            preds = model.predict(preprocess(image))[0]
            idx = np.argmax(preds)

            st.session_state.idd = info["classes"][idx]
            st.session_state.ic = preds[idx] * 100
        else:
            st.warning("⚠️ Upload medical image")

    if st.session_state.idd:
        st.success(f"Disease: {st.session_state.idd}")
        st.plotly_chart(
            confidence_gauge(st.session_state.ic, "#7a1f6a", "#e6b7d8"),
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# 🟢 MEDFUSION – INTEGRATED DIAGNOSIS
# =====================================================
elif page == "MedFusion Integrated Diagnosis":
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.markdown("<h3 class='fusion-title'>MEDFUSION<br><small>Integrated Diagnosis</small></h3>", unsafe_allow_html=True)

    if st.session_state.sd and st.session_state.idd:
        sc = st.session_state.sc / 100
        ic = st.session_state.ic / 100

        final_disease = st.session_state.sd if sc >= ic else st.session_state.idd
        final_conf = min((sc + ic) / 2 + 0.05, 1.0) * 100

        # 🔹 1️⃣ TABLE FIRST
        df = pd.DataFrame({
            "Diagnosis": ["Patient Symptoms", "Medical Image", "MedFusion"],
            "Disease": [st.session_state.sd, st.session_state.idd, final_disease],
            "Confidence Score (%)": [
                f"{st.session_state.sc:.0f}",
                f"{st.session_state.ic:.0f}",
                f"{final_conf:.0f}"
            ]
        })
        st.table(df)

        # 🔹 2️⃣ CONFIDENCE SCORE
        st.plotly_chart(
            confidence_gauge(final_conf, "#2e7d32", "#c8e6c9"),
            use_container_width=True
        )

        # 🔹 3️⃣ PATIENT INFORMATION
        st.markdown("### Patient Information")
        st.write(f"**Name:** {st.session_state.pname}")
        st.write(f"**Age:** {st.session_state.age}")
        st.write(f"**Gender:** {st.session_state.gender}")


        # 🔹 4️⃣ FINAL DISEASE
        st.success(f"FINAL DISEASE: {final_disease}")

    else:
        st.warning("Run both predictions to see MedFusion result")

    st.markdown("</div>", unsafe_allow_html=True)
