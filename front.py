import streamlit as st
import requests


API_URL = "http://52.64.185.126:8000/predict"

st.header("Insurance Premium Category Predictor")
st.markdown('#### Enter your details below')

age = st.number_input("Age",min_value=1,max_value=119,value=35)
weight = st.number_input("Weight (Kg)",min_value=1,value=69)
height = st.number_input("Height (m)",min_value=0.00000000001,value=1.5)
income_lpa= st.number_input("Annual Income (lpa)",min_value=1,value=10)
smoker = st.selectbox("Are you a smoker",['True','False'])
city = st.text_input("City",value="Mumbai")
occupation = st.selectbox("Occupation",['retired', 'freelancer', 'student', 'government_job', 'business_owner', 'unemployed', 'private_job'])


if st.button("Predict Premium Category"):
    input_data = {
        "age": age,
        "weight": weight,
        "height": height,
        "income_lpa": income_lpa,
        "smoker": smoker,
        "city": city,
        "occupation": occupation
    }

    try:
        response = requests.post(API_URL,json=input_data, timeout=10)
        result = response.json()

        if response.status_code==200 and "response" in result:
            prediction = result["response"]
            st.success(f"Predicted Insurance Premium Category: **{prediction['predicted_category']}**")
            st.write("🔍 Confidence:", prediction["confidence"])
            st.write("📊 Class Probabilities:")
            st.json(prediction["class_probabilities"])
        else:
            st.error(f"API Error: {response.status_code}")
            st.write(result)

    except requests.exceptions.ConnectionError:
        st.error("❌ Could not connect to the FastAPI server. Make sure it's running.")




# User → Streamlit (localhost:8501) → HTTP request → FastAPI in Docker on EC2 (:8000) → model → prediction











