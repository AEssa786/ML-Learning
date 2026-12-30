"""
Extreme Gradient Boosting (XGBoost)
Gradient boosting on steroids
A more sophisticated implementation of Gradient boosting
Does regularization and second-order optimization better

Regularization
Our gradient boosting model became overconfident without improving accuracy
Regularization introduces penalties or constraints to discourage unnecessary model complexity
Essentially, it changes the optimization objective from:
Objective = Prediction Loss
To:
Objective = Prediction Loss + Complexity Penalty

Second-order optimization
Gradient tells us the direction and rate at which a function changes
XGBoost uses the second derivative to understand the curvature of the loss function

First Derivative = How quickly the loss is changing
Second Derivative = How quickly that rate of change is changing
"""

from xgboost import XGBClassifier
import numpy as np
import pandas as pd
from time import perf_counter
from sklearn.metrics import log_loss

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

actual = y_test

"""
New parameter:
objective= "binary:logistic" - Configure binary classification using a logistic objective
eval_metric="logloss" - Use log loss as the evaluation metric
tree_method="hist" - Use an efficient histogram-based tree construction algorithm
n_jobs = 1 - Use a single process thread since this is a small experiment 
"""
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    objective= "binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=1
)

model.fit(x_train, y_train)

#sklearn stuff still applies
classPrediction = model.predict(x_test)
probaPrediction = model.predict_proba(x_test)
#accuracy = model.score(x_test, y_test)
importances = model.feature_importances_

print(f"Initial model: \nClass Prediction: \n{classPrediction} \n\nProba Predictions: \n{probaPrediction} \n\nImportances: {importances}")


truePositives = ((actual == 1) & (classPrediction == 1)).sum()
trueNegatives = ((actual == 0) & (classPrediction == 0)).sum()
falsePositives = (actual < classPrediction).sum()
falseNegatives = (actual > classPrediction).sum()

accuracy = (truePositives + trueNegatives) / (len(actual))
recall = truePositives / (truePositives + falseNegatives)
precision = truePositives / (truePositives + falsePositives)
f1Score = 2 * ((precision * recall) / (precision + recall))

logLoss = log_loss(y_test, probaPrediction)

print(f"\nInitial Model Stats: \nAccuracy: {accuracy} \nPrecision: {precision} \nRecall: {recall} \nF1 Score: {f1Score}\n\n")

rows = []

trees = [10, 100, 100, 100, 100, 100]
learningRate = [ 0.1, 0.1, 0.01, 0.1, 0.1, 0.1]
depth = [3, 3, 3, 3, 3, 3]
regLambda = [1, 1, 1, 0, 10, 1]
gamma = [0, 0, 0, 0, 0, 1]

for i in range(len(trees)):
    tModel = XGBClassifier(
        n_estimators= trees[i],
        learning_rate= learningRate[i],
        max_depth= depth[i],
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1,
        reg_lambda=regLambda[i],
        gamma=gamma[i]
    )

    start = perf_counter()
    tModel.fit(x_train, y_train)
    elapsed = perf_counter() - start

    predicted = tModel.predict(x_test)
    probaPredicted = tModel.predict_proba(x_test)

    truePositives = ((actual == 1) & (predicted == 1)).sum()
    trueNegatives = ((actual == 0) & (predicted == 0)).sum()
    falsePositives = (actual < predicted).sum()
    falseNegatives = (actual > predicted).sum()

    accuracy = (truePositives + trueNegatives) / (len(actual))
    recall = truePositives / (truePositives + falseNegatives)
    precision = truePositives / (truePositives + falsePositives)
    f1Score = 2 * ((precision * recall) / (precision + recall))

    logLoss = log_loss(y_test, probaPredicted)

    rows.append({"Trees": trees[i], "Depth": depth[i], "Rate": learningRate[i], "Lambda": regLambda[i], "Gamma": gamma[i], "Time (s)": elapsed, "Accuracy": accuracy, "F1 Score": f1Score, "Log Loss": logLoss})

results = pd.DataFrame(rows)
print(results)