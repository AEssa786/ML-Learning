"""
Hyperparameter tuning
Hyperparameters are just what we call the parameters we were putting in the model when
defining it, like the learning rate, number of trees, etc.

Grid Search
A search over a predefined set of hyperparameter combinations
So instead of giving specific values as hyperparameters, you give a list of them
and it'll train different models with each combo

Scikit learn has a built in function for this
"""

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import numpy as np
from time import perf_counter
import pandas as pd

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

kf = StratifiedKFold(
    n_splits = 5,
    shuffle=True,
    random_state=42
)

paramGrid = {
    "n_estimators": [10, 50, 100],
    "max_depth": [1, 3, None]
}

search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=paramGrid,
    cv=kf,
    scoring="f1",
    n_jobs=-1
)

search.fit(x, y)

print(search.best_params_)
print(search.best_score_)
print(search.best_estimator_)
#print(search.cv_results_)

#Task
tParamGrid = {
    "n_estimators": [10, 20, 50, 100],
    "max_depth": [1, 2, 3, None],
    "min_samples_leaf": [1, 2, 3]
}

tSearch = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=tParamGrid,
    cv=kf,
    scoring="f1",
    n_jobs=-1
)

start = perf_counter()
tSearch.fit(x,y)
duration = perf_counter() - start

print("\nTask 2 (F1 Scoring) Results:")
print(f"Best Hyperparameters: {tSearch.best_params_}")
print(f"Best mean F1 Score: {tSearch.best_score_}")
print(f"Search Duration: {duration}s")

print(f"\nBest Performing configs:")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

t2Best = pd.DataFrame(tSearch.cv_results_)
print(t2Best.sort_values("rank_test_score", ascending=True).head())

t3Search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=tParamGrid,
    cv=kf,
    scoring="neg_log_loss",
    n_jobs=-1
)

start = perf_counter()
t3Search.fit(x,y)
duration = perf_counter() - start

print("\nTask 3 (Log Loss Scoring) Results:")
print(f"Best Hyperparameters: {t3Search.best_params_}")
print(f"Best mean Log Loss Score: {-t3Search.best_score_}")
print(f"Search Duration: {duration}s")

print(f"\nBest Performing configs:")

t2Best = pd.DataFrame(t3Search.cv_results_)
print(t2Best.sort_values("rank_test_score", ascending=True).head())