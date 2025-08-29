import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load saved model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# App title
st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details below to check the risk of diabetes.")

# Input fields
preg = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
age = st.number_input("Age", min_value=1, max_value=120, value=30)

# Prediction button
if st.button("Predict"):
    # Prepare input
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ Oops! The model predicts that the patient **has diabetes**.")
    else:
        st.success("🎉 Great! The model predicts that the patient **does not have diabetes**.")

# Extra: Feature importance visualization
if st.checkbox("Show Feature Importance"):
    features = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DPF","Age"]
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": features, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=False)

    st.subheader("Feature Importance")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x="Importance", y="Feature", data=fi_df, ax=ax, palette="Blues_d")
    st.pyplot(fig)
