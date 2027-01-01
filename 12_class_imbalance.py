"""
Class Imbalance
The ratio between 2 different classes in a dataset and balancing their importance in
training. So like in a dataset of 95% low risk and 5% high risk, an algorithm which
disregards the 5% would be 95% accurate but completely useless.

Can do this in a few ways
Class weighting	- Makes mistakes involving minority classes more costly during training
Oversampling -Increases the representation of minority-class samples
Undersampling - Reduces the representation of majority-class samples
SMOTE - Generates synthetic minority-class samples using existing samples
Threshold tuning - Adjusts the probability required to classify something as positive
"""
from difflib import restore

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, make_scorer, precision_score
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import cross_validate
import pandas as pd
import numpy as np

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

#Get the number of positive and negative samples in each dataset
for name, labels in [("train", y_train), ("test", y_test)]:
    arr = np.asarray(labels)
    pos = int((arr == 1).sum())
    neg = int((arr == 0).sum())
    print(f"{name}: positive={pos} ({pos / len(arr):.1%}), negative={neg} ({neg / len(arr):.1%})")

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

for model_name, algorithm in models.items():
    model = clone(algorithm)

    # Cross-validation on training data
    scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=5,
        scoring={
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": "recall",
            "f1": "f1"
        }
    )

    # Train final model
    model.fit(x_train, y_train)

    # Evaluate on unseen test data
    predictions = model.predict(x_test)

    #Confusion Matrix - gives a 2D Numpy array with the metrics we want
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    #Assign those metrics to variables
    tn, fp, fn, tp = cm.ravel()

    rows.append({
        "Model": model_name,
        "Mean Accuracy": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "Mean Recall": scores["test_recall"].mean(),
        "Recall Std": scores["test_recall"].std(),
        "Mean F1": scores["test_f1"].mean(),
        "F1 Std": scores["test_f1"].std(),
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn
    })

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
results = pd.DataFrame(rows)
print(results)