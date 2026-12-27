"""
Random Forests
A decision tree is a single tree determining the output
A single tree can make mistakes
So instead, we gather the council of trees to vote on the verdict
We make multiple trees and combine their decisions to get the result
Like if we had 5 trees, 2 voted not late and 3 votes late, the result would be 60% overdue

We need to train each tree on different data or different conditions though. Can do it
in 2 ways:

Bootstrap sampling (or Bootstrap Aggregation (Bagging)):
Training each tree on randomly sampled versions of the dataset
So some samples might appear multiple times in one trees training data, while others may
not appear at all

Random Feature Selection:
Randomly restricts trees to selected subsets of features of each sample
So like 1 could be only trained on Historical late payment rate, while another is
only trained on credit util
This prevents the entire forest from relying on the same pattern
"""

import numpy as np
import pandas as pd
from time import perf_counter
from sklearn.ensemble import RandomForestClassifier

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

"""
n_estimators = How many decision trees we want
bootstrap = whether to use bootstrap sampling
min_samples_leaf = Min number of training samples required in a leaf
max_features = Number of candidate features considered at each split
n_jobs = parallel processing
Then max_depth and random_state are the same
"""
# model = RandomForestClassifier(
#     n_estimators=100,
#     random_state=42
# )
#
# model.fit(x_train, y_train)
#
# classPredictions = model.predict(x_test)
# probaPredictions = model.predict_proba(x_test)
#
# def evaluate(actual, predicted):
#     truePositives = ((actual == 1) & (predicted == 1)).sum()
#
#     trueNegatives = ((actual == 0) & (predicted == 0)).sum()
#
#     falsePositives = (actual < predicted).sum()
#
#     falseNegatives = (actual > predicted).sum()
#
#     accuracy = (truePositives + trueNegatives) / (len(actual))
#     print(f"Accuracy: {accuracy}")
#
#     precision = truePositives / (truePositives + falsePositives)
#     print(f"Precision: {precision}")
#
#     # How many that were overdue did we predict
#     recall = truePositives / (truePositives + falseNegatives)
#     print(f"Recall: {recall}")
#
#     # Combination of precision and recall
#     f1Score = 2 * ((precision * recall) / (precision + recall))
#     print(f"F1 Score: {f1Score}")
#
# print("Test Stats:")
# evaluate(y_test, classPredictions)
#
# print("\nTraining Stats:")
# evaluate(y_train, model.predict(x_train))
#
# featureImportances = pd.Series(
#     model.feature_importances_
# ).sort_values(ascending=False)
#
# print(f"\nFeature Importances:\n{featureImportances}")
#
#
# model5 = RandomForestClassifier(
#     n_estimators=5,
#     random_state=42
# )
#
# model5.fit(x_train, y_train)
#
# classPredictions5 = model5.predict(x_test)
# probaPredictions5 = model5.predict_proba(x_test)
#
# print("\n\nTest Stats 5:")
# evaluate(y_test, classPredictions5)
#
# print("\nTraining Stats 5:")
# evaluate(y_train, model5.predict(x_train))
#
# featureImportances5 = pd.Series(
#     model5.feature_importances_
# ).sort_values(ascending=False)
#
# print(f"\nFeature Importances 5:\n{featureImportances5}")
#
#
# model20 = RandomForestClassifier(
#     n_estimators=20,
#     random_state=42
# )
#
# model20.fit(x_train, y_train)
#
# classPredictions20 = model20.predict(x_test)
# probaPredictions20 = model20.predict_proba(x_test)
#
# print("\n\nTest Stats 20:")
# evaluate(y_test, classPredictions20)
#
# print("\nTraining Stats 20:")
# evaluate(y_train, model20.predict(x_train))
#
# featureImportances20 = pd.Series(
#     model20.feature_importances_
# ).sort_values(ascending=False)
#
# print(f"\nFeature Importances 5:\n{featureImportances20}")

"""
In the above exercise, 20 and 100 tree forests performed identically, so at some point
we're getting diminishing returns and just wasting compute resources, so we basically
brute force find the optimal number of trees
"""

treeCounts = [1, 5, 10, 20, 50, 100, 200, 500]

trainingTimes = pd.DataFrame(columns=["Trees", "Time (s)", "Accuracy", "F1 Score"])
rows = []
actual = y_test

for count in treeCounts:
    tryModel = RandomForestClassifier(
        n_estimators=count,
        random_state=42
    )
    start = perf_counter()
    tryModel.fit(x_train, y_train)
    elapsed = perf_counter() - start

    predicted = tryModel.predict(x_test)

    truePositives = ((actual == 1) & (predicted == 1)).sum()
    trueNegatives = ((actual == 0) & (predicted == 0)).sum()
    falsePositives = (actual < predicted).sum()
    falseNegatives = (actual > predicted).sum()

    accuracy = (truePositives + trueNegatives) / (len(actual))
    recall = truePositives / (truePositives + falseNegatives)
    precision = truePositives / (truePositives + falsePositives)
    f1Score = 2 * ((precision * recall) / (precision + recall))

    rows.append({"Trees": count, "Time (s)": elapsed, "Accuracy": accuracy, "F1 Score": f1Score})

trainingTimes = pd.concat([trainingTimes, pd.DataFrame(rows)], ignore_index=True)

print(trainingTimes)

