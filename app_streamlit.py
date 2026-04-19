import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load(r"C:\Users\basha\OneDrive\Desktop\ml project\house_price_model.pkl")

# Streamlit UI
st.title("🏠 House Price Prediction App")
st.write("Enter the house details below to predict the price:")

# Input fields for all 13 features
sqft_living = st.number_input("Living Area (sqft)", min_value=500, max_value=10000, value=2000)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
floors = st.number_input("Number of Floors", min_value=1, max_value=5, value=1)
waterfront = st.selectbox("Waterfront View (0 = No, 1 = Yes)", [0, 1])
view = st.slider("View Quality (0-4)", 0, 4, 0)
condition = st.slider("Condition (1-5)", 1, 5, 3)
grade = st.slider("Grade (1-13)", 1, 13, 7)
sqft_above = st.number_input("Sqft Above Ground", min_value=400, max_value=10000, value=1500)
sqft_basement = st.number_input("Sqft Basement", min_value=0, max_value=5000, value=500)
yr_built = st.number_input("Year Built", min_value=1900, max_value=2025, value=2005)
lat = st.number_input("Latitude", min_value=47.0, max_value=48.0, value=47.6)
long = st.number_input("Longitude", min_value=-123.0, max_value=-121.0, value=-122.2)

# Predict button
if st.button("Predict Price 💰"):
    # Create dataframe with feature names matching training data
    input_data = pd.DataFrame([{
        'sqft_living': sqft_living,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'floors': floors,
        'waterfront': waterfront,
        'view': view,
        'condition': condition,
        'grade': grade,
        'sqft_above': sqft_above,
        'sqft_basement': sqft_basement,
        'yr_built': yr_built,
        'lat': lat,
        'long': long
    }])
    
    # Predict
    predicted_price = model.predict(input_data)[0]
    
    # Display result
    st.success(f"🏡 Estimated House Price: ${predicted_price:,.2f}")

