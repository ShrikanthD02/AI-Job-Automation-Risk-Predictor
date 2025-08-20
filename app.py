
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import textwrap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Job Automation Risk Predictor", page_icon="🤖", layout="centered")

st.title("🤖 AI Job Automation Risk Predictor")
st.write("Enter job details to estimate the automation risk (Low / Medium / High).")

MODEL_PATH = "automation_risk_model.pkl"
DATASET_PATH = "AI_Job_Automation_Risk_Dataset.csv"

@st.cache_resource(show_spinner=False)
def load_or_train_model():
    # Try to load pre-trained pipeline
    if Path(MODEL_PATH).exists():
        try:
            pipe = joblib.load(MODEL_PATH)
            return pipe, None
        except Exception as e:
            st.warning(f"Failed to load saved model. Will retrain from CSV. Error: {e}")

    # Fallback: train from CSV
    if not Path(DATASET_PATH).exists():
        st.error("Dataset not found. Please ensure AI_Job_Automation_Risk_Dataset.csv is present.")
        st.stop()

    df = pd.read_csv(DATASET_PATH)
    X = df.drop(columns=['Automation_Risk'])
    y = df['Automation_Risk']

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    preprocess = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
            ('num', StandardScaler(), num_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=250, random_state=42)
    pipe = make_pipeline(preprocess, model)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Save for next time
    try:
        joblib.dump(pipe, MODEL_PATH)
    except Exception:
        pass

    return pipe, float(acc)

pipe, fallback_acc = load_or_train_model()

st.sidebar.header("Job Inputs")

industries = ["Technology","Healthcare","Finance","Education","Retail","Manufacturing","Logistics"]
skill_types = ["Cognitive","Manual","Service","Creative","Technical"]
education_levels = ["High School","Diploma","Bachelor","Master","PhD"]

job_title = st.text_input("Job Title", value="")

industry = st.selectbox("Industry", options=industries)
skill_type = st.selectbox("Skill Type", options=skill_types)
education = st.selectbox("Education Level", options=education_levels)
experience = st.slider("Experience (Years)", 0, 30, 1)
ai_exposure = st.slider("AI Exposure Level (0-10)", 0.0, 10.0, 5.0, 0.1)
human_interaction = st.slider("Human Interaction Score (0-10)", 0.0, 10.0, 6.0, 0.1)
decision_complexity = st.slider("Decision Making Complexity (0-10)", 0.0, 10.0, 5.0, 0.1)
salary = st.number_input("Median Salary (INR)", min_value=100000, max_value=5000000, value=500000, step=10000)

if st.button("Predict Risk"):
    input_df = pd.DataFrame([{
        "Job_Title": job_title if job_title else "Job",
        "Industry": industry,
        "Skill_Type": skill_type,
        "Education_Level": education,
        "Experience_Years": experience,
        "AI_Exposure_Level": ai_exposure,
        "Human_Interaction_Score": human_interaction,
        "Decision_Making_Complexity": decision_complexity,
        "Median_Salary_INR": salary
    }])

    proba = None
    try:
        proba = pipe.predict_proba(input_df)[0]
        classes = list(pipe.classes_)
        pred_idx = int(np.argmax(proba))
        pred_class = classes[pred_idx]
        st.subheader(f"Predicted Automation Risk: **{pred_class}**")
    except Exception:
        pred_class = pipe.predict(input_df)[0]
        st.subheader(f"Predicted Automation Risk: **{pred_class}**")

    # Probability chart (if available)
    if proba is not None:
        st.write("Class Probabilities")
        plt.figure()
        plt.bar(classes, proba)
        plt.xlabel("Class")
        plt.ylabel("Probability")
        st.pyplot(plt.gcf())

    with st.expander("What influenced this prediction?"):
        st.write(textwrap.dedent("""
        This model uses features like **AI_Exposure_Level** (higher often increases risk),
        **Human_Interaction_Score** and **Decision_Making_Complexity** (higher often reduce risk),
        along with **Industry**, **Skill_Type**, **Education_Level**, **Experience_Years**, and **Median_Salary_INR**.
        For deeper explainability, consider adding SHAP in a later version.
        """))

st.markdown("---")
st.caption("Tip: Run the notebook to generate automation_risk_model.pkl for best results. If missing, the app trains a quick model from the CSV.")
