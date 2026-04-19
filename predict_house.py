

import numpy as np
import joblib
import pandas as pd

# Load the saved RandomForest model
model = joblib.load(r"C:\Users\basha\OneDrive\Desktop\ml project\house_price_model.pkl")

# Same feature order as used in training
feature_names = [
    'sqft_living', 'bedrooms', 'bathrooms', 'floors',
    'waterfront', 'view', 'condition', 'grade',
    'sqft_above', 'sqft_basement', 'yr_built', 'lat', 'long'
]

# Example custom input (you can change values here)
data_dict = {
    'sqft_living': 1500,
    'bedrooms': 4,
    'bathrooms': 2,
    'floors': 1,
    'waterfront': 0,
    'view': 0,
    'condition': 3,
    'grade': 7,
    'sqft_above': 1200,
    'sqft_basement': 400,
    'yr_built': 2005,
    'lat': 47.6,
    'long': -122.2
}

# Convert to DataFrame to preserve feature names
input_df = pd.DataFrame([data_dict])

# Predict price
predicted_price = model.predict(input_df)[0]

print(f"🏠 Predicted Price: ${predicted_price:,.2f}")
