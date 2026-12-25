"""
Logistic Regression
Calculates the Linear regression first, then applies something called the
Sigmoid Function
a function which maps every finite real number to a value between 0 and 1
which is what we need when predicting the chance that a payment will be late
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

x_train = np.array([
    [3, 0.25, 0.05],
    [22, 0.90, 0.60],
    [7, 0.50, 0.15],
    [30, 0.95, 0.80],
    [5, 0.40, 0.10],
    [18, 0.80, 0.45],
    [12, 0.65, 0.30],
    [25, 0.85, 0.70],
    [2, 0.90, 0.05],
    [14, 0.55, 0.25]
])

y_train = np.array([
    0, 1, 0, 1, 0, 1, 1, 1, 0, 0
])

#Training is exactly the same
model = LogisticRegression()
model.fit(x_train, y_train)

print(f"Learned coefficients: {model.coef_}")
print(f"Learned intercept: {model.intercept_}")

#But now we have 2 predictions
# Our Normal one, which is yes or no, it will be late:
classPrediction = model.predict(x_train)
print(classPrediction)
print(f"Shape: {np.shape(classPrediction)}")

#and another, predict probability, the actual chance it will be late
probaPrediction = model.predict_proba(x_train)
print(probaPrediction)
print(f"Shape: {np.shape(probaPrediction)}")

"""
It will give back 2 values for class 0, not late, and class 1, overdue. Those
values are the chances of each occuring. 
"""

def sigmoid(x):
    return 1/(1+np.exp(-x))

weightedSum = np.dot(model.coef_[0], x_train[0])
logit = weightedSum + model.intercept_[0]

print(sigmoid(logit) * 100)

x_test = np.array([
    [4,  0.60, 0.20],
    [12, 0.87, 0.35],
    [18, 0.35, 0.45],
    [25, 0.92, 0.80],
    [8,  0.95, 0.30],
    [9,  0.45, 0.10],
    [15, 0.60, 0.40],
    [14, 0.25, 0.20],
    [2,  0.95, 0.05],
    [21, 0.75, 0.55],
    [11, 0.50, 0.30],
    [16, 0.90, 0.20]
])

y_test = np.array([
    0, 1, 0, 1, 1, 0,
    1, 0, 0, 1, 0, 1
])

testClassPredictions = model.predict(x_test)
print(testClassPredictions)

def evaluate(actual, predicted):
    truePositives = ((actual == 1) & (predicted == 1)).sum()

    trueNegatives = ((actual == 0) & (predicted == 0)).sum()

    falsePositives = (actual < predicted).sum()

    falseNegatives = (actual > predicted).sum()

    accuracy = (truePositives + trueNegatives) / (len(actual))
    print(f"\nAccuracy: {accuracy}")

    precision = truePositives / (truePositives + falsePositives)
    print(f"Precision: {precision}")

    # How many that were overdue did we predict
    recall = truePositives / (truePositives + falseNegatives)
    print(f"Recall: {recall}")

    # Combination of precision and recall
    f1Score = 2 * ((precision * recall) / (precision + recall))
    print(f"F1 Score: {f1Score}")

evaluate(y_test, testClassPredictions)

#Changing the threshold for probably late payments from 50%
testProbabilities = model.predict_proba(x_test)[:, 1]
customPredictions = (testProbabilities >= 0.3).astype(int)

print(f"\nMetrics for 0.3:")
evaluate(y_test, customPredictions)

customPredictions = (testProbabilities >= 0.5).astype(int)
print(f"\nMetrics for 0.5:")
evaluate(y_test, customPredictions)

customPredictions = (testProbabilities >= 0.7).astype(int)
print(f"\nMetrics for 0.7:")
evaluate(y_test, customPredictions)
