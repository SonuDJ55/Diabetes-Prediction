import streamlit as st
import pandas as pd
import joblib

# load model
model = joblib.load(r"E:\Python Projects\ML\Diabetes Prediction\notebooks\logistic_pipeline.pkl")

st.title("🩺 Diabetes Risk Prediction App")
st.write("Enter the patient's vitals below to calculate risk probability:")

# Create input fields for the user (matching your feature names)
glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0)
pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=33)

if st.button("Calculate Risk"):
    # Create a single-row DataFrame matching the exact feature names expected by the pipeline
    input_data = pd.DataFrame([[glucose, bp, skin, insulin, bmi, pedigree, age]], 
                               columns=['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
    
    # Predict probability using your pipeline
    prob = model.predict_proba(input_data)[0][1]
    
    st.subheader(f"Calculated Diabetes Probability: {prob*100:.2f}%")
    if prob > 0.5:
        st.error("High Risk Group: Further clinical screening recommended.")
    else:
        st.success("Low Risk Group.")