"""
Decision Trees
Uses historical data to determine which features to evaluate,
which threshold to use, order of decisions, when to create
another branch, when to stop splitting data

Impurity is a measure of how mixed classes within a node are

We can use Gini Impurity to determine how mixed classes
within a group are. For binary classification it uses:
Gini = 1 - (p0^2 + p1^2)
where p0 = proportion of class 0 samples and
p1 = proportion of class 1 samples

Gini 0 means every sample belongs to the same class
Gini 0.5 is the max impurity for binary classification
Lower is better class seperation

Essentially, the algorithm evaluates potential split points
across multiple features and chooses a split that produces
the greatest impurity reduction.

Then it repeats that process recursively for the resulting
child nodes.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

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

#Training the model
#Random state adds controlled randomness to the algorithm, somehow making the
# results more reproducible, 42 is just the see for that randomness, can be any number
#Max depth is how many layers the tree can have to prevent overfitting
model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42,
    max_depth=3
)

model.fit(x_train, y_train)

#Represent the tree as text
print(export_text(
    model,
    feature_names=[
        "averageDelay",
        "creditUtil",
        "lateRate"
    ]
))

pracModel = DecisionTreeClassifier(
    criterion="gini"
)

pracModel.fit(x_train, y_train)

print(export_text(
    pracModel,
    feature_names=[
        "averageDelay",
        "creditUtil",
        "lateRate"
    ]
))

predictions = pracModel.predict(x_test)

for i in range(len(predictions)):
    if predictions[i] == y_test[i]:
        print(f"Prediction for Sample {i}: {predictions[i]} vs Label: {y_test[i]} \nVerdict: Correct! ")
    else:
        print(f"Prediction for Sample {i}: {predictions[i]} vs Label: {y_test[i]} \nVerdict: Incorrect! ")

def evaluate(actual, predicted):
    truePositives = ((actual == 1) & (predicted == 1)).sum()

    trueNegatives = ((actual == 0) & (predicted == 0)).sum()

    falsePositives = (actual < predicted).sum()

    falseNegatives = (actual > predicted).sum()

    accuracy = (truePositives + trueNegatives) / (len(actual))
    print(f"Accuracy: {accuracy}")

    precision = truePositives / (truePositives + falsePositives)
    print(f"Precision: {precision}")

    # How many that were overdue did we predict
    recall = truePositives / (truePositives + falseNegatives)
    print(f"Recall: {recall}")

    # Combination of precision and recall
    f1Score = 2 * ((precision * recall) / (precision + recall))
    print(f"F1 Score: {f1Score}")

print("\nNo Restriction Stats:")
evaluate(y_test, predictions)

pracModel1 = DecisionTreeClassifier(
    criterion="gini",
    max_depth=1
)

pracModel2 = DecisionTreeClassifier(
    criterion="gini",
    max_depth=2
)

pracModel1.fit(x_train, y_train)
pracModel2.fit(x_train, y_train)

predictions1 = pracModel1.predict(x_test)
predictions2 = pracModel2.predict(x_test)

print("\nMax Depth 1 stats:")
evaluate(y_test, predictions1)

print("\nMax Depth 2 stats:")
evaluate(y_test, predictions2)

print(f"\n{pracModel.predict_proba(x_test)}")
print(predictions)