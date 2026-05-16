# ============================================
# Task 01: House Price Prediction
# Linear Regression Model
# Dataset: Kaggle House Prices - Advanced Regression Techniques
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. Load the Dataset
# ============================================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nFirst 5 rows:")
print(train.head())

# ============================================
# 2. Feature Selection & Exploration
# ============================================
# GrLivArea = Above ground living area (square footage)
# BedroomAbvGr = Number of bedrooms above ground
# FullBath = Number of full bathrooms
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

data = train[features + [target]].copy()
print("\nDataset Info:")
print(data.info())
print("\nStatistical Summary:")
print(data.describe())
print("\nMissing values:")
print(data.isnull().sum())

# ============================================
# 3. Data Visualization
# ============================================
# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# Scatter plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(features):
    axes[i].scatter(data[col], data[target], alpha=0.5, color='teal')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('SalePrice')
    axes[i].set_title(f'{col} vs SalePrice')
plt.tight_layout()
plt.show()

# Distribution of target
plt.figure(figsize=(8, 5))
sns.histplot(data[target], kde=True, color='green')
plt.title('Distribution of SalePrice')
plt.tight_layout()
plt.show()

# ============================================
# 4. Train the Linear Regression Model
# ============================================
X = data[features]
y = data[target]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Display coefficients
print("\n" + "=" * 40)
print("Model Coefficients:")
print("=" * 40)
for feat, coef in zip(features, model.coef_):
    print(f"  {feat}: {coef:,.2f}")
print(f"  Intercept: {model.intercept_:,.2f}")

# Print regression equation
print(f"\nEquation: Price = {model.intercept_:.0f} "
      f"+ ({model.coef_[0]:.0f} × SqFt) "
      f"+ ({model.coef_[1]:.0f} × Bedrooms) "
      f"+ ({model.coef_[2]:.0f} × Bathrooms)")

# ============================================
# 5. Model Evaluation
# ============================================
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 40)
print("Model Performance:")
print("=" * 40)
print(f"MAE  : ${mae:,.2f}")
print(f"MSE  : {mse:,.2f}")
print(f"RMSE : ${rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# Plot Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='purple')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted House Prices')
plt.tight_layout()
plt.show()

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.5, color='orange')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.tight_layout()
plt.show()

# Residual distribution
plt.figure(figsize=(8, 5))
sns.histplot(residuals, kde=True, color='skyblue')
plt.title('Distribution of Residuals')
plt.xlabel('Residuals')
plt.tight_layout()
plt.show()

# ============================================
# 6. Predict on New Data
# ============================================
def predict_price(sqft, bedrooms, bathrooms):
    new_house = pd.DataFrame([[sqft, bedrooms, bathrooms]], columns=features)
    predicted = model.predict(new_house)[0]
    return predicted

# Example predictions
print("\n" + "=" * 40)
print("Sample Predictions:")
print("=" * 40)
print(f"2000 sqft, 3 bed, 2 bath -> ${predict_price(2000, 3, 2):,.2f}")
print(f"1500 sqft, 2 bed, 1 bath -> ${predict_price(1500, 2, 1):,.2f}")
print(f"2500 sqft, 4 bed, 3 bath -> ${predict_price(2500, 4, 3):,.2f}")

# ============================================
# 7. Generate Kaggle Submission File
# ============================================
test_features = test[features].fillna(test[features].median())
test_predictions = model.predict(test_features)

submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': test_predictions
})
submission.to_csv('submission.csv', index=False)
print("\n✅ Submission file 'submission.csv' created successfully!")
print(submission.head())
