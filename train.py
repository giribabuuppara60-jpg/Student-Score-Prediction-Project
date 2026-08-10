import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("C:/Users/chris/OneDrive/Desktop/Student-Score-Prediction-Project/Data/StudentsPerformance.csv")

# print(df.head())   --- First 5 records
# print(df.info())   --- All details
# Check for missing values
# print("Missing Values:")
# print(df.isnull().sum())
# Dataset shape
# print("Dataset Shape:")
# print(df.shape)

encoder = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = encoder.fit_transform(df[col])
print("/nEncoded Dataset:")
print(df.head())

y = df["math score"]
# Feature variables
X = df.drop("math score", axis=1)
print(X.head())
print(y.head())
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)
# ==========================================
# Step 6: Train Linear Regression Model
# ==========================================

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression model trained successfully!")


# ==========================================
# Step 7: Make Predictions
# ==========================================

y_pred = model.predict(X_test)

print("\nPredicted Math Scores:")
print(y_pred[:10])


# ==========================================
# Step 8: Evaluate Linear Regression
# ==========================================

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nLinear Regression Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# ==========================================
# Step 9: Train Random Forest
# ==========================================

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")


# ==========================================
# Step 10: Random Forest Predictions
# ==========================================

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Predictions:")
print(rf_pred[:10])


# ==========================================
# Step 11: Evaluate Random Forest
# ==========================================

rf_mae = mean_absolute_error(y_test, rf_pred)

rf_mse = mean_squared_error(y_test, rf_pred)

rf_rmse = np.sqrt(rf_mse)

rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Results:")
print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)


# ==========================================
# Step 12: Compare Models
# ==========================================

print("\n========== MODEL COMPARISON ==========")

print("\nLinear Regression:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("\nRandom Forest:")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)


# ==========================================
# Step 13: Save Model
# ==========================================

import joblib

joblib.dump(rf_model, "student_score_model.pkl")

print("\nRandom Forest model saved successfully!")