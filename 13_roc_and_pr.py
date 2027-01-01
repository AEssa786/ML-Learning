"""
ROC-AUC and Precision-Recall Curves

ROC stands for Receiver Operating Characteristic.
A ROC curve plots two metrics against each other across different classification thresholds:
True Positive Rate (TPR):
    TPR = TP / (TP+FN)
False Positive Rate (FPR):
    FPR = FP / (FP+TN)

AUC stands for Area Under the Curve.
Instead of visually comparing entire ROC curves, we calculate the area beneath them.

ROC-AUC measures how likely the model is to assign a higher risk score to a randomly
selected positive sample than a randomly selected negative sample, counting ties as half.

Precision-recall curves
ROC-AUC is useful, but class imbalance can make ROC performance appear more favourable
than the practical usefulness of the predictions.
A precision-recall curve instead plots:
- Precision
- Recall
"""

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import cross_validate
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#Generate synthetic classification datasets
x, y = make_classification(
    n_samples=2000,
    n_features=3,
    n_informative=3,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.95, 0.05],
    class_sep=0.8,
    random_state=42
)

#Split the data into testing and training datasets
#Stratify preserves the class proportions across both splits
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y,
)

modelA = DummyClassifier(strategy="most_frequent")
modelB = LogisticRegression()
modelC = LogisticRegression(
    class_weight="balanced"
)
modelD = RandomForestClassifier(
    random_state=42,
    n_estimators=50,
    class_weight="balanced"
)
modelE = RandomForestClassifier(
    random_state=42,
    n_estimators=50,
)

models = {
    "Dummy Classifier": modelA,
    "Logistic Regression": modelB,
    "Weighted Logistic Regression": modelC,
    "Random Forest": modelE,
    "Weighted Random Forest": modelD
}

rows = []
graphInfo = []
graph2Info = []

for model_name, algorithm in models.items():
    model = clone(algorithm)

    # Train final model
    model.fit(x_train, y_train)

    y_score = model.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, y_score)
    ap = average_precision_score(y_test, y_score)

    rows.append({
        "Model": model_name,
        "ROC-AUC": auc,
        "Average Precision": ap
    })

    fpr, tpr, thresholds = roc_curve(y_test, y_score)

    graphInfo.append({
        "Label": model_name,
        "fpr": fpr,
        "tpr": tpr
    })

    precision, recall, thresholds = precision_recall_curve(y_test, y_score)

    graph2Info.append({
        "Label": model_name,
        "pre": precision,
        "rec": recall
    })

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
results = pd.DataFrame(rows)
print(results)

colours = ["blue", "green", "purple", "yellow", "red", "orange"]

for i in range(len(graphInfo)):
    graph = graphInfo[i]
    plt.plot(
        graph["fpr"],
        graph["tpr"],
        color=colours[i],
        label=graph["Label"],
        marker="o"
    )

plt.title("Model Comparison: FPR vs TPR")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.grid(True)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guessing"
)

plt.legend()
plt.show()

for i in range(len(graph2Info)):
    graph = graph2Info[i]
    plt.plot(
        graph["rec"],
        graph["pre"],
        color=colours[i],
        label=graph["Label"],
        marker="o"
    )

plt.title("Model Comparison: Precision vs Recall")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.grid(True)

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    label="No Skill"
)
plt.legend()
plt.show()