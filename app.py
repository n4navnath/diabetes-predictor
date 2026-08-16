import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Diabetes Predictor", layout="wide")
st.title("🩺 Diabetes Risk Predictor using PIMA Dataset")

# 1. LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv") # तुझी file आहे
    return df

df = load_data()
columns = df.columns[:-1] # 'Outcome' सोडून

# 2. TRAIN MODEL + GET METRICS
@st.cache_resource
def train_and_evaluate():
    X = df[columns]
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    return model, acc, pre, rec, f1

model, accuracy, precision, recall, f1 = train_and_evaluate()

# 3. INPUT FORM
with st.form("input_form"):
    st.subheader("Enter Patient Data")
    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose", 0, 300, 120)
        bp = st.number_input("BloodPressure", 0, 200, 70)
    with col2:
        skin = st.number_input("SkinThickness", 0, 100, 20)
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    with col3:
        dpf = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 30)

    submitted = st.form_submit_button("Check Risk")

# 4. PREDICTION
if submitted:
    input_data = [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]]
    input_df = pd.DataFrame(input_data, columns=columns)

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1] * 100

    st.success(f"**Predicted Risk: {prob:.2f}%**")
    if prediction == 1:
        st.error("⚠️ High Risk")
    else:
        st.info("✅ Low Risk")

    # 5. FEATURE IMPORTANCE GRAPH
    st.subheader("Feature Importance")
    importances = model.feature_importances_
    importance_df = pd.DataFrame({'Feature': columns, 'Importance': importances}).sort_values('Importance')

    fig, ax = plt.subplots()
    ax.barh(importance_df['Feature'], importance_df['Importance'])
    ax.set_xlabel("Importance")
    st.pyplot(fig)

# 6. SHOW METRICS FOR PAPER
st.sidebar.header("Model Performance")
st.sidebar.write(f"**Accuracy:** {accuracy*100:.2f}%")
st.sidebar.write(f"**Precision:** {precision:.2f}")
st.sidebar.write(f"**Recall:** {recall:.2f}")
st.sidebar.write(f"**F1-Score:** {f1:.2f}")