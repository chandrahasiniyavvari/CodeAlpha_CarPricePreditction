# Car Price Prediction with Machine Learning
## CodeAlpha Data Science Internship — Task 3
**Author:** Chandra Hasini

## About
Built a machine learning model to predict used car selling prices based on
features like present price, mileage, fuel type, transmission, and car age.
Trained on a dataset of 301 cars.

## Libraries Used
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Steps Covered
1. Collected car-related features (301 cars, 9 columns)
2. Data preprocessing & feature engineering (Car_Age, one-hot encoding)
3. Train-test split (80% train, 20% test)
4. Trained two regression models — Linear Regression & Random Forest
5. Evaluated models using MAE, RMSE, and R² score

## Model Results

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | 1.22 | 1.87 | 0.85 |
| Random Forest | 0.64 | 0.97 | 0.96 |

**Random Forest** was selected as the final model with 96% accuracy (R² score).

## Key Findings
- `Present_Price` (showroom price) is the most important feature, contributing
  88% to the model's predictions.
- Random Forest outperformed Linear Regression, capturing non-linear
  relationships in car pricing that a straight-line model missed.
- Linear Regression even predicted a negative price for one car, showing its
  limitation on this dataset — Random Forest avoided this issue.

## Files in this Repository
- `CodeAlpha_CarPricePrediction.py` — full source code
- `car_data.csv` — dataset used
- `car_step1_eda.png` — exploratory data analysis charts
- `car_step2_correlation.png` — feature correlation heatmap
- `car_step3_model_evaluation.png` — actual vs predicted price comparison
- `car_step4_feature_importance.png` — feature importance ranking
