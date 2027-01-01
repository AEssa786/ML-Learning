"""
Cross-validation
We can train models, but how much can we trust them?

K-Fold Cross validation
Instead of dividing data in testing and training sets once, we divide the dev database
into K groups (fold), then repeatedly train new models using different folds each time
So like basically, training 5 models, averaging their accuracy, giving
a more reliable estimate of how well our algorithm and hyperparameters generalise.

We don't just want average though, we want consistency, so we also measure standard
deviation

Stratified K-Fold
Regular K-fold doesn't explicitly preserve the proportions of classes
Stratified K-fold tries to maintain approximately the same class distribution in each
fold. So like if our whole database of invoices had:
80% non-overdue
20% overdue
It would try keep that same ratio for each fold
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.model_selection import cross_validate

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

# Let's combine the datasets into one big dev dataset
x = np.vstack((x_train, x_test))
y = np.concatenate((y_train, y_test))

"""
n_splits - number of folds
shuffle - shuffle the data before assigning folds
"""
kf = StratifiedKFold(
    n_splits = 5,
    shuffle=True,
    random_state=42
)

def evaluate(actual, predicted):
    truePositives = ((actual == 1) & (predicted == 1)).sum()

    trueNegatives = ((actual == 0) & (predicted == 0)).sum()

    falsePositives = (actual < predicted).sum()

    falseNegatives = (actual > predicted).sum()

    accuracy = (truePositives + trueNegatives) / (len(actual))

    precision = truePositives / (truePositives + falsePositives)

    # How many that were overdue did we predict
    recall = truePositives / (truePositives + falseNegatives)

    # Combination of precision and recall
    f1Score = 2 * ((precision * recall) / (precision + recall))

    return accuracy, f1Score

models = [
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    LogisticRegression(),
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42,
        max_depth=3
    ),
    GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),
    XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        objective= "binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1
    )
]

rows = []

count = 0

for algorithm in models:

    model = clone(algorithm)

    model_name = (
        algorithm.steps[-1][1].__class__.__name__
        if hasattr(algorithm, "steps")
        else algorithm.__class__.__name__
    )

    # Indices - plural of index
    # Get the indexes of samples assigned to each group
    for trainIndices, valIndices in kf.split(x, y):

        count += 1

        print(f"Training Indices: {trainIndices}")
        print(f"Validation Indices: {valIndices}\n")

        trainFeatures = x[trainIndices]
        trainLabels = y[trainIndices]

        validFeatures = x[valIndices]
        validLabels = y[valIndices]

        model.fit(trainFeatures, trainLabels)

        prediction = model.predict(validFeatures)
        probaPrediction = model.predict_proba(validFeatures)

        logLoss = log_loss(validLabels, probaPrediction)
        metrics = evaluate(validLabels, prediction)

        rows.append({
            "Model": model_name,
            "Accuracy": metrics[0],
            "F1": metrics[1],
            "Log Loss": logLoss
        })

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

results = pd.DataFrame(rows)
print(results)

metric_cols = ["Accuracy", "F1", "Log Loss"]

summary = results.groupby("Model", sort=False)[metric_cols].agg(["mean", "std"], numeric_only=True)
print(f"\n{summary}")


"""
All of the above, there's a built in function for it:
"""

scores = cross_validate(
    model,
    x,
    y,
    cv=kf,
    scoring=[
        "accuracy",
        "f1",
        "precision",
        "recall",
        "neg_log_loss"
    ]
)

print(f"\n\n{scores["test_accuracy"],
scores["test_f1"],
scores["test_precision"],
scores["test_recall"],
scores["test_neg_log_loss"],
scores["fit_time"],
scores["score_time"]}")

print("\n\nUsing the Built in Method:\n")

newRows = []

count = 0

#Build in method trains algorithms on the different folds automatically
for algorithm in models:
    model = clone(algorithm)

    scores = cross_validate(
        model,
        x,
        y,
        cv=kf,
        scoring=[
            "accuracy",
            "f1",
            "precision",
            "recall",
            "neg_log_loss"
        ]
    )

    model_name = (
        algorithm.steps[-1][1].__class__.__name__
        if hasattr(algorithm, "steps")
        else algorithm.__class__.__name__
    )

    newRows.append({
        "Model": model_name,
        "Mean Accuracy": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "Mean F1": scores["test_f1"].mean(),
        "F1 Std": scores["test_f1"].std(),
        "Mean Log Loss": -scores["test_neg_log_loss"].mean(),
        "Log Loss Std": scores["test_neg_log_loss"].std()
    })

newResults = pd.DataFrame(newRows)
print(newResults)
