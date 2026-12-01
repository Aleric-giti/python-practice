# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# CREATE DATASET

data = {
    "Advertising_Spend": [2000, 3000, 2500, 4000, 3500, None, 5000, 4500, 3000, 3800],
    "Store_Size": [1500, 2000, 1800, 2200, None, 2100, 2500, 2400, 2000, 2300],
    "Customers": [200, 250, 230, 300, 280, 260, 320, 310, 270, None],
    "Promotion": ["Yes", "No", "Yes", "Yes", "No", "No", "Yes", "Yes", "No", "Yes"],
    "Sales": [40000, 50000, 45000, 60000, 52000, 48000, 65000, 63000, 51000, 59000]
}

df = pd.DataFrame(data)

print("RAW DATASET")
print(df)


# HANDLE MISSING VALUES
num_cols = ["Advertising_Spend", "Store_Size", "Customers"]

imputer = SimpleImputer(strategy="mean")
df[num_cols] = imputer.fit_transform(df[num_cols])

print("\nMissing Values After Imputation")
print(df.isnull().sum())


# ENCODE CATEGORICAL VALUES
df["Promotion"] = df["Promotion"].map({
    "Yes": 1,
    "No": 0
})


# FEATURE SCALING
df_scaled = df.copy()

scaler = StandardScaler()
df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])

print("\nSCALED DATASET")
print(df_scaled.head())


# SPLIT FEATURES AND TARGET
X = df_scaled[
    [
        "Advertising_Spend",
        "Store_Size",
        "Customers",
        "Promotion"
    ]
]

y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# SIMPLE LINEAR REGRESSION
simple = LinearRegression()
simple.fit(
    X_train[["Advertising_Spend"]],
    y_train
)


# MULTIPLE LINEAR REGRESSION
multi = LinearRegression()
multi.fit(
    X_train,
    y_train
)


# POLYNOMIAL REGRESSION
poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

X_train_p = poly.fit_transform(X_train)


x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.figure(figsize=(8, 5))
plt.plot(x, y, 'b-', linewidth=2, label='sin(x)')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Sine Wave')
plt.legend()
plt.grid(True)
plt.show()