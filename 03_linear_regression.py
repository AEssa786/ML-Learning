import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

"""
Using Linear Regression is basically a linear (straight line) graph function from like grade 9
Formula is y=wx+b (we learned it as y=mx+c)
y is the predicted outcome, x is the input value, w is the weight (coefficient) and
b is the Bias (intercept, where the graph should hit the y axis)
"""

x_train = np.array([
    [2], [4], [6], [8], [10],
    [12], [15], [18], [20], [24]
])

y_train = np.array([
    3, 7, 6, 11, 14,
    13, 18, 22, 23, 29
])

#Define which algorithm to use
model = LinearRegression()

#Basically a complicated built-in version of learnWeights from lesson 1
#So we feed it the training data
model.fit(x_train, y_train)

print(f"Weights: {model.coef_}")
print(f"Bias: {model.intercept_}")

#predict the next point
print(f"Prediction for sample 10: {model.predict([[10]])}")

x_test = np.array([
    [3], [9], [14], [21], [25]
])

y_test = np.array([
    5, 10, 18, 24, 31
])

"""
Calculating the Mean Absolute Error of the engine
As in, how far of is the prediction from the actuals
"""

predicted_y = model.predict(x_test)

for i in range(len(x_test)):
    print(f"Prediction for {x_test[i]}: {predicted_y[i]} vs Label: {y_test[i]}")

errors = np.empty(len(x_test), dtype=float)

print(f"Absolute Prediction Errors: {np.abs(y_test - predicted_y, out=errors)}")

averageError = errors.mean()

print(f"Average absolute error: {averageError}")

"""
Scikit-learn already has this built in tho
"""

mae = mean_absolute_error(y_test, predicted_y)
print(mae)


