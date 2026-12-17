from pathlib import Path
import glob

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Stroke Prediction", page_icon="🧠")
st.title("🧠 Stroke Risk Prediction (KNN)")
st.caption("Educational project only - not a medical diagnosis.")

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["gender", "age", "hypertension", "heart_disease",
            "work_type", "avg_glucose_level", "bmi"]
GENDER_MAP = {"Male": 0, "Female": 1, "Other": -1}
WORK_MAP = {"Private": 0, "Self-employed": 1, "Govt_job": 2, "children": -1, "Never_worked": -2}


def train_from_csv(csv_path):
    """Fallback: model.pkl na mile ya load na ho to dataset se KNN bana lo."""
    from imblearn.over_sampling import SMOTE
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(csv_path)
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())
    df["gender"] = df["gender"].map(GENDER_MAP)
    df["work_type"] = df["work_type"].map(WORK_MAP)
    df = df.dropna(subset=FEATURES + ["stroke"])
    X, y = SMOTE(random_state=42).fit_resample(df[FEATURES], df["stroke"])
    model = Pipeline([("scale", StandardScaler()),
                      ("KNN", KNeighborsClassifier(n_neighbors=5))])
    return model.fit(X, y)


@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_model():
    # 1) model.pkl dhoondo (app.py ke folder mein, ya repo ke kisi bhi folder mein)
    candidates = [BASE_DIR / "model.pkl", Path("model.pkl")]
    candidates += [Path(p) for p in glob.glob(str(BASE_DIR / "**" / "model.pkl"), recursive=True)]
    for path in candidates:
        if path.exists():
            try:
                return joblib.load(path)
            except Exception:
                break  # version mismatch wagera -> fallback

    # 2) fallback: dataset CSV se train karo
    csvs = glob.glob(str(BASE_DIR / "**" / "*stroke*.csv"), recursive=True)
    if csvs:
        return train_from_csv(csvs[0])
    return None


model = load_model()

if model is None:
    st.error(
        "Model file nahi mili. GitHub repo mein `app.py` ke saath `model.pkl` "
        "(ya `healthcare-dataset-stroke-data.csv`) upload karein, phir app reboot karein."
    )
    st.stop()

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", list(GENDER_MAP))
    age = st.number_input("Age", 0, 120, 50)
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart disease", ["No", "Yes"])
with col2:
    work_type = st.selectbox("Work type", list(WORK_MAP))
    glucose = st.number_input("Avg. glucose level", 40.0, 400.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 70.0, 25.0)

if st.button("Predict"):
    row = pd.DataFrame([[
        GENDER_MAP[gender], age, int(hypertension == "Yes"), int(heart_disease == "Yes"),
        WORK_MAP[work_type], glucose, bmi
    ]], columns=FEATURES)

    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1]

    if pred == 1:
        st.error(f"High stroke risk predicted (score: {prob:.0%})")
    else:
        st.success(f"Low stroke risk predicted (score: {prob:.0%})")
    st.caption("Model SMOTE data par train hua hai, isliye score asli probability nahi, sirf risk indicator hai.")
