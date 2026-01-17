import streamlit as st
import numpy as np
import pickle

with open('final_model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)


mean_values = [41.885856, 0.07485, 0.03942, 27.320767, 5.527507, 138.058060]
std_values  = [22.516840, 0.26315, 0.194593, 6.636783, 1.070672, 40.708136]

# page config
st.set_page_config(
    page_title="Diabetes Prediction",
    layout="centered"
)

st.markdown(
    "<h1 style='text-align:center;'>🩺 Diabetes Prediction System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center; color:gray;'>Predict diabetes risk using clinical features</p>",
    unsafe_allow_html=True
)

st.divider()

age = st.slider('Age', 0, 100, 30)

hypertension = st.radio(
    'Hypertension',
    [0, 1],
    format_func=lambda x: 'Yes' if x == 1 else 'No',
    horizontal=True
)

heart_disease = st.radio(
    'Heart Disease',
    [0, 1],
    format_func=lambda x: 'Yes' if x == 1 else 'No',
    horizontal=True
)

bmi = st.slider('BMI', 10.0, 50.0, 25.0, step=0.1)
HbA1c_level = st.slider('HbA1c Level', 4.0, 15.0, 7.0, step=0.1)
blood_glucose_level = st.slider('Blood Glucose Level', 50, 400, 100)

st.divider()

# feature scaling
def scale_features(age, hypertension, heart_disease, bmi, HbA1c_level, blood_glucose_level):
    features = [
        age, hypertension, heart_disease,
        bmi, HbA1c_level, blood_glucose_level
    ]
    scaled = [(x - mean) / std for x, mean, std in zip(features, mean_values, std_values)]
    return scaled

# prediction
if st.button("🔍 Predict Diabetes", use_container_width=True):

    scaled_features = scale_features(
        age, hypertension, heart_disease,
        bmi, HbA1c_level, blood_glucose_level
    )

    prediction = loaded_model.predict([scaled_features])
    probability = loaded_model.predict_proba([scaled_features])[0][1]

    st.markdown("## Prediction Result")

    if prediction[0] == 1:
        st.error(
            f"⚠️ **Diabetes Detected**\n\n"
            f"**Risk Probability:** {probability:.2%}"
        )
    else:
        st.success(
            f"✅ **No Diabetes Detected**\n\n"
            f"**Risk Probability:** {probability:.2%}"
        )

    st.progress(probability)
