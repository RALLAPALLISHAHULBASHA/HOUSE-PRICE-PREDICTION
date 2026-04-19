 # Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load the Dataset
df = pd.read_csv(r"C:\Users\basha\OneDrive\Desktop\ml project\kc_house_data.csv")

# Display first few rows and info
print(" First 5 Rows of Dataset:")
print(df.head())
print("\n Dataset Info:")
print(df.info())

# Drop columns that don’t help prediction
df = df.drop(['id', 'date', 'zipcode'], axis=1)

# Check for missing values
print("\n Missing Values in Each Column:")
print(df.isnull().sum())

# Correlation heatmap (optional visualization)
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True)['price'].sort_values(ascending=False).to_frame(),
            annot=True, cmap='coolwarm')
plt.title("Feature Correlation with Price")
plt.show()

# Select useful features (independent variables) and target
X = df[['sqft_living', 'bedrooms', 'bathrooms', 'floors',
        'waterfront', 'view', 'condition', 'grade',
        'sqft_above', 'sqft_basement', 'yr_built', 'lat', 'long']]
y = df['price']

# Split Data into Train and Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and Train the Model (Random Forest for higher accuracy)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Evaluate the Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n Model Performance Summary:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")
print(f"Model Accuracy: {r2 * 100:.2f}%")

# Visualize Actual vs Predicted Prices
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Predict for Custom Input
sample = np.array([[2000, 3, 2, 1, 0, 0, 3, 7, 1500, 500, 1990, 47.6, -122.2]])
predicted_price = model.predict(sample)
print(f"\n Predicted Price for 2000 sqft, 3 bed, 2 bath, 1 floor: ${predicted_price[0]:,.2f}")

# Save the Model
save_path = r"C:\Users\basha\OneDrive\Desktop\ml project\house_price_model.pkl"
joblib.dump(model, save_path)
print(f"\n✅ Model saved successfully at: {save_path}")
