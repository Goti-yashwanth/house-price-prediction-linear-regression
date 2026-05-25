import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ======================
# DATASET LOADING
# ======================

df = pd.read_csv("Housing.csv")

print("First 5 rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# ======================
# DATA CLEANING
# ======================

binary_cols = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea'
]

for col in binary_cols:
    df[col] = df[col].map({
        'yes':1,
        'no':0
    })

df['furnishingstatus'] = df[
    'furnishingstatus'
].map({
    'furnished':2,
    'semi-furnished':1,
    'unfurnished':0
})

# ======================
# FEATURE ENGINEERING
# ======================

# Total rooms
df['total_rooms'] = (
    df['bedrooms']
    + df['bathrooms']
)

# Area per bedroom
df['area_per_bedroom'] = (
    df['area']
    / df['bedrooms']
)

# Luxury score
df['luxury_score'] = (
    df['airconditioning']
    + df['guestroom']
    + df['parking']
    + df['prefarea']
)

# ======================
# INPUT FEATURES
# ======================

X = df[[
    'area',
    'bedrooms',
    'bathrooms',
    'stories',
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'parking',
    'prefarea',
    'furnishingstatus',
    'total_rooms',
    'area_per_bedroom',
    'luxury_score'
]]

y = df['price']

# ======================
# SPLIT DATA
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================
# LINEAR REGRESSION
# ======================

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

predictions = model.predict(
    X_test
)

# ======================
# EVALUATION
# ======================

r2 = r2_score(
    y_test,
    predictions
)

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

print("\nModel Results")

print("R2 Score:",r2)

print("MAE:",mae)

print("MSE:",mse)

print("\nPredicted Prices")

print(predictions[:10])

# ======================
# GRAPH
# ======================

plt.scatter(
    y_test,
    predictions
)

plt.xlabel(
    "Actual Price"
)

plt.ylabel(
    "Predicted Price"
)

plt.title(
    "Actual vs Predicted House Prices"
)

plt.show()