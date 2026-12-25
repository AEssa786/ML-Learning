"""
Multiple Linear Regression
Lesson 3, we used just 1 variable (historical average payment delay) to predict the next
payment, but in real life it would depend on multiple factors, so we need to
calculate based on multiple variables weighted differently, like lesson 1
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

x_train = np.array([
    [2,  0.20, 0.05],
    [5,  0.40, 0.15],
    [8,  0.35, 0.20],
    [12, 0.70, 0.35],
    [15, 0.80, 0.50],
    [20, 0.90, 0.65],
    [3,  0.85, 0.10],
    [7,  0.25, 0.40],
    [18, 0.45, 0.30],
    [25, 0.95, 0.80],
    [10, 0.60, 0.20],
    [30, 0.75, 0.90],
    [14, 0.30, 0.55],
    [4,  0.65, 0.25],
    [22, 0.50, 0.70]
])

y_train = np.array([
    4, 9, 10, 17, 24,
    30, 13, 12, 21, 35,
    15, 38, 18, 14, 27
])

x_test = np.array([
    [6,  0.30, 0.15],
    [12, 0.55, 0.40],
    [20, 0.80, 0.60],
    [5,  0.90, 0.10],
    [28, 0.40, 0.75],
    [16, 0.70, 0.35]
])

y_test = np.array([
    9, 17, 28, 16, 29, 22
])

#Training is exactly the same
model = LinearRegression()

model.fit(x_train, y_train)

#1 intercept, but will give 3 coefficients which represents the weights of the 3 columns
print(f"Learned coefficient: {model.coef_}")
print(f"Learned Bias: {model.intercept_}")

predictions = model.predict(x_test)

for i in range(len(predictions)):
    print(f"Prediction for Sample {i}: {predictions[i]} vs Label: {y_test[i]}")

errors = (np.abs(y_test - predictions)).mean()

print(f"My calculated mae: {errors}")

mae = mean_absolute_error(y_test, predictions)
print(f"Scikit mae: {mae}")

#Can manually do prediction like this
for i in range(len(x_test)):
    print(f"My prediction for sample {[i]}: {np.dot(x_test[i], model.coef_) + model.intercept_} vs Scikit score: {predictions[i]}")

x_train_single = x_train[:, 0:1]

x_test_single = x_test[:, 0:1]

bonusModel = LinearRegression()
bonusModel.fit(x_train_single, y_train)

bonusPredictions = bonusModel.predict(x_test_single)

print(f"\n--------------Bonus--------------------")
for i in range(len(bonusPredictions)):
    print(f"Prediction for Sample {i}: {bonusPredictions[i]} vs Label: {y_test[i]}")
