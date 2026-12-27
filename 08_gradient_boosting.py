"""
Gradient Boosting
Instead of multiple trees calculating all at once and averaging the outcome
Gradient Boosting still has multiple trees, but they run in sequence, and instead
of each one calculating their own results on different parameter, they run corrections
on the previous trees result, fine-tuning the result with each pass
"""

from sklearn.ensemble import GradientBoostingClassifier
import numpy as np
from time import perf_counter
import pandas as pd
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

# Parameters are all the same as a random forest, with the addition of:
# learning_rate = The contribution of each successive tree
# Lower learning rate means more gradual and cautious learning, longer time but potentially
# more accurate
# Learning rate and n_estimators have a large effect on the outcomes
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

model.fit(x_train, y_train)

classPrediction = model.predict(x_test)
probaPrediction = model.predict_proba(x_test)

print(f"Initial model: \nClass Prediction: \n{classPrediction} \nProba Predictions: \n{probaPrediction}")

importances = model.feature_importances_
print(f"\nFeature Importances:\n{importances}")
print(f"\nInitial Model Accuracy: \n{model.score(x_test, y_test)}\n")

"""
There's a big issue with the above model
It's predicting stuff with 99.998% certainty, yet 3 were wrong. It was nearly 100%
confident in its prediction that turned out wrong

So we introduce something called Log Loss, which heavily penalises confident incorrect predictions
Lower score is better
"""

print(f"Log Loss on the initial model:\n{log_loss(y_test, probaPrediction)}\n")

#Let's experiment
trees = [10, 50, 100, 100, 100, 100]
learningRate = [ 0.1, 0.1, 0.1, 0.01, 0.5, 0.1]
depth = [3, 3, 3, 3, 3, 1]

rows = []
actual = y_test

for i in range(len(trees)):
    tModel = GradientBoostingClassifier(
        n_estimators= trees[i],
        learning_rate= learningRate[i],
        max_depth= depth[i],
        random_state=42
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

    rows.append({"Trees": trees[i], "Depth": depth[i], "Rate": learningRate[i], "Time (s)": elapsed, "Accuracy": accuracy, "F1 Score": f1Score, "Log Loss": logLoss})

results = pd.DataFrame(rows)
print(results)

"""
The above shows that more boosting rounds don't always improve accuracy
and a lower learning rate can reduce overconfidence
"""
