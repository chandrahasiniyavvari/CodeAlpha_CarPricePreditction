# ============================================================
#  CodeAlpha Data Science Internship — Task 3
#  Car Price Prediction with Machine Learning
#  Author : Chandra Hasini
#  GitHub : CodeAlpha_CarPricePrediction
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1 — COLLECT CAR-RELATED FEATURES
# ============================================================
print("="*60)
print("STEP 1: Collecting Car-Related Features")
print("="*60)

df = pd.read_csv('car_data.csv')
print(f"\nShape    : {df.shape}")
print(f"Features : {df.columns.tolist()}")
print(df.head())
print(f"\nMissing values:\n{df.isnull().sum()}")

# ============================================================
# STEP 2 — DATA PREPROCESSING & FEATURE ENGINEERING
# ============================================================
print("\n" + "="*60)
print("STEP 2: Data Preprocessing & Feature Engineering")
print("="*60)

# Feature engineering: Car_Age is more meaningful than raw Year
current_year = datetime.now().year
df['Car_Age'] = current_year - df['Year']

# Drop Car_Name (too many unique text values, not useful for regression)
# Drop Year (replaced by Car_Age)
df_model = df.drop(['Car_Name', 'Year'], axis=1)

# One-hot encode categorical columns: Fuel_Type, Selling_type, Transmission
df_model = pd.get_dummies(df_model, columns=['Fuel_Type', 'Selling_type', 'Transmission'], drop_first=True)

print(f"\nAfter feature engineering, shape: {df_model.shape}")
print(f"Final columns: {df_model.columns.tolist()}")
print(df_model.head())

# ── EDA Visualization ──
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle('Car Price Prediction — Exploratory Data Analysis', fontsize=16, fontweight='bold', y=1.01)

ax = axes[0][0]
ax.hist(df['Selling_Price'], bins=25, color='blue', edgecolor='white', alpha=0.8)
ax.set_title('Distribution of Selling Price', fontsize=12, fontweight='bold')
ax.set_xlabel('Selling Price (in Lakhs)')
ax.set_ylabel('Frequency')
ax.grid(True, alpha=0.3, linestyle='--')

ax = axes[0][1]
ax.scatter(df['Present_Price'], df['Selling_Price'], alpha=0.6, color='green', s=40)
ax.set_title('Present Price vs Selling Price', fontsize=12, fontweight='bold')
ax.set_xlabel('Present Price (in Lakhs)')
ax.set_ylabel('Selling Price (in Lakhs)')
ax.grid(True, alpha=0.3, linestyle='--')

ax = axes[1][0]
fuel_avg = df.groupby('Fuel_Type')['Selling_Price'].mean().sort_values(ascending=False)
bars = ax.bar(fuel_avg.index, fuel_avg.values, color=['blue','orange','green'], alpha=0.85, edgecolor='white')
for bar, val in zip(bars, fuel_avg.values):
    ax.text(bar.get_x()+bar.get_width()/2, val+0.2, f'{val:.1f}', ha='center', fontweight='bold')
ax.set_title('Avg Selling Price by Fuel Type', fontsize=12, fontweight='bold')
ax.set_ylabel('Avg Selling Price (in Lakhs)')
ax.grid(True, alpha=0.3, axis='y', linestyle='--')

ax = axes[1][1]
ax.scatter(df['Car_Age'], df['Selling_Price'], alpha=0.6, color='red', s=40)
ax.set_title('Car Age vs Selling Price', fontsize=12, fontweight='bold')
ax.set_xlabel('Car Age (Years)')
ax.set_ylabel('Selling Price (in Lakhs)')
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('car_step1_eda.png', dpi=160, bbox_inches='tight')
print("\nEDA chart saved!")

# ── Correlation Heatmap ──
fig, ax = plt.subplots(figsize=(9, 7))
corr = df_model.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('car_step2_correlation.png', dpi=160, bbox_inches='tight')
print("Correlation chart saved!")

# ============================================================
# STEP 3 — TRAIN-TEST SPLIT
# ============================================================
X = df_model.drop('Selling_Price', axis=1)
y = df_model['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

# ============================================================
# STEP 4 — TRAIN REGRESSION MODELS
# ============================================================
print("\n" + "="*60)
print("STEP 4: Training Regression Models")
print("="*60)

# Model 1: Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Model 2: Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Both models trained successfully!")

# ============================================================
# STEP 5 — MODEL EVALUATION
# ============================================================
print("\n" + "="*60)
print("STEP 5: Model Evaluation")
print("="*60)

for name, pred in [('Linear Regression', lr_pred), ('Random Forest', rf_pred)]:
    mae  = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2   = r2_score(y_test, pred)
    print(f"\n{name}:")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  R2 Score : {r2:.4f}")

# Feature importance from Random Forest
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"\nFeature Importance (Random Forest):\n{importance}")

# ── Actual vs Predicted Visualization ──
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Model Evaluation — Actual vs Predicted', fontsize=16, fontweight='bold')

ax = axes[0]
ax.scatter(y_test, lr_pred, alpha=0.6, color='blue', s=50)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_title('Linear Regression: Actual vs Predicted', fontsize=12, fontweight='bold')
ax.set_xlabel('Actual Selling Price')
ax.set_ylabel('Predicted Selling Price')
ax.grid(True, alpha=0.3, linestyle='--')

ax = axes[1]
ax.scatter(y_test, rf_pred, alpha=0.6, color='green', s=50)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_title('Random Forest: Actual vs Predicted', fontsize=12, fontweight='bold')
ax.set_xlabel('Actual Selling Price')
ax.set_ylabel('Predicted Selling Price')
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('car_step3_model_evaluation.png', dpi=160, bbox_inches='tight')
print("\nModel evaluation chart saved!")

# ── Feature Importance Chart ──
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(importance.index[::-1], importance.values[::-1], color='blue', alpha=0.8, edgecolor='white')
for bar, val in zip(bars, importance.values[::-1]):
    ax.text(val+0.01, bar.get_y()+bar.get_height()/2, f'{val:.3f}', va='center', fontweight='bold')
ax.set_title('Feature Importance (Random Forest)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(True, alpha=0.3, axis='x', linestyle='--')
plt.tight_layout()
plt.savefig('car_step4_feature_importance.png', dpi=160, bbox_inches='tight')
print("Feature importance chart saved!")

print("\n" + "="*60)
print("✅ TASK 3 COMPLETE — Car Price Prediction Model Built!")
print(f"   Best Model: Random Forest (R2 = {r2_score(y_test, rf_pred):.4f})")
print("="*60)
