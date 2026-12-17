import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Stroke Prediction", page_icon="🧠")
st.title("🧠 Stroke Risk Prediction (KNN)")
st.caption("Educational project only - not a medical diagnosis.")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

FEATURES = ["gender", "age", "hypertension", "heart_disease",
            "work_type", "avg_glucose_level", "bmi"]

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.number_input("Age", 0, 120, 50)
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart disease", ["No", "Yes"])
with col2:
    work_type = st.selectbox("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    glucose = st.number_input("Avg. glucose level", 40.0, 400.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 70.0, 25.0)

gender_map = {"Male": 0, "Female": 1, "Other": -1}
work_map = {"Private": 0, "Self-employed": 1, "Govt_job": 2, "children": -1, "Never_worked": -2}

if st.button("Predict"):
    row = pd.DataFrame([[
        gender_map[gender], age, int(hypertension == "Yes"), int(heart_disease == "Yes"),
        work_map[work_type], glucose, bmi
    ]], columns=FEATURES)

    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1]

    if pred == 1:
        st.error(f"High stroke risk predicted (score: {prob:.0%})")
    else:
        st.success(f"Low stroke risk predicted (score: {prob:.0%})")
    st.caption("Model SMOTE data par train hua hai, isliye score asli probability nahi, sirf risk indicator hai.")
