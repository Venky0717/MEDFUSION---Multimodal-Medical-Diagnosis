import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import plotly.graph_objects as go

st.set_page_config(page_title="Medical Image Diagnosis", layout="centered")

# =====================================================
# PURPLE / VIOLET UI
# =====================================================
st.markdown("""
<style>
body {
    background-color: #f7eef4;
}

.title {
    text-align: center;
    color: #6a145a;
    font-size: 26px;
    font-weight: bold;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    color: #6a145a;
    font-size: 13px;
    margin-bottom: 20px;
}

.label {
    color: #6a145a;
    font-weight: bold;
    margin-top: 15px;
}

div[data-baseweb="select"] > div {
    background-color: #f1d8ea !important;
    border: 2px solid #a03b8c !important;
    border-radius: 10px;
}

section[data-testid="stFileUploader"] {
    background-color: #f1d8ea;
    border: 2px dashed #a03b8c;
    border-radius: 12px;
    padding: 10px;
}

section[data-testid="stFileUploader"] label {
    color: #6a145a;
    font-weight: bold;
}

.stButton>button {
    background: linear-gradient(90deg, #8e3a7c, #b84da3);
    color: white;
    font-weight: bold;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("<div class='title'>MEDICAL IMAGES</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>BASED DIAGNOSIS</div>", unsafe_allow_html=True)

# =====================================================
# MODEL CONFIG (UNCHANGED)
# =====================================================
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

    "Skin Photos (General Diseases)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\6_skin_general.h5",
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
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\11_mri_brain.h5",
        "classes": ["Normal", "Glioma", "Meningioma", "Pituitary", "Tumor"]
    },

    "Fundus Photography (Eye Diseases)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\12_fundus_eye.h5",
        "classes": ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]
    },

    "Endoscopy (Digestive Tract)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\13_endoscopy_digestive.h5",
        "classes": ["AVM", "GERD", "Normal", "Ulcer"]
    },

    "Dermoscopic (Breast)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\14_dermoscopic_breast.h5",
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
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\16_ct_skull.h5",
        "classes": ["Fracture", "Normal"]
    },

    "CT Scan (Lung)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\17_ct_lung.h5",
        "classes": ["Normal", "Benign", "Malignant"]
    },

    "CT Scan (Liver)": {
        "path": r"C:\Users\krish\OneDrive\Desktop\Med_Fusion_Project\Med_img\models\18_ct_liver.h5",
        "classes": ["Healthy", "Hepatic Steatosis"]
    }
}


# =====================================================
# PREPROCESS
# =====================================================
def preprocess(img, size=224):
    img = img.resize((size, size))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

# =====================================================
# UI
# =====================================================
st.markdown("<div class='label'>Select Medical Image Type</div>", unsafe_allow_html=True)
medical_type = st.selectbox("", MODEL_CONFIG.keys())

st.markdown("<div class='label'>Upload Medical Image</div>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("Drag and drop image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

# =====================================================
# PREDICT
# =====================================================
if st.button("PREDICT DISEASE"):
    if uploaded_file is None:
        st.warning("Please upload a medical image")
    else:
        info = MODEL_CONFIG[medical_type]
        model = tf.keras.models.load_model(info["path"])

        img = preprocess(image)
        preds = model.predict(img)[0]
        idx = np.argmax(preds)
        confidence = preds[idx] * 100

        st.success(f"Diagnosis: **{info['classes'][idx]}**")

        # =====================================================
        # CONFIDENCE ARC (PURPLE)
        # =====================================================
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={'suffix': "%", 'font': {'color': "#6a145a"}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#8e3a7c"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#6a145a",
                'steps': [
                    {'range': [0, 50], 'color': '#f3cce6'},
                    {'range': [50, 100], 'color': '#d89acb'}
                ],
            }
        ))

        fig.update_layout(height=150, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
