import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_validate
import joblib


# difference between groupkfold and kfold cross validation in 



# bias variance tradeoff


# Use your existing fitted/best SVM pipeline

best_svm = joblib.load('saved_models/svc_search_tunned.joblib')
svm = best_svm


df = pd.read_csv('audio_features/gtzan_5s_features.csv')
df_train = pd.read_csv("Data/gtzan_train.csv")
df_test = pd.read_csv("Data/gtzan_test.csv")

df.columns
df_train.columns

groups = df_train['file'].reset_index(drop=True)
X_train = df_train.drop(columns=["file", "genre", "segment", "start_sec"]).reset_index(drop=True)
y_train = df_train["genre"].reset_index(drop=True)

X_train.columns


X_test = df_test.drop(columns=["file", "genre", "segment", "start_sec"])
y_test = df_test['genre']

     
cv = GroupKFold(n_splits=5, shuffle = True, random_state = 42)

C_values = np.logspace(-2, 3, 10)

train_scores = []
cv_scores = []
cv_std = []

cv = GroupKFold(n_splits=5)

for C in C_values:
    model = clone(svm).set_params(model__C=C)

    results = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups,  # original audio file IDs
        cv=cv,
        scoring="f1_macro",
        return_train_score=True,
        n_jobs=-1
    )

    train_scores.append(results["train_score"].mean())
    cv_scores.append(results["test_score"].mean())
    cv_std.append(results["test_score"].std())

# Plot
plt.figure(figsize=(10, 6))

plt.plot(C_values, train_scores, marker="o", label="Training Macro F1")
plt.errorbar(
    C_values, cv_scores, yerr=cv_std,
    marker="o", capsize=4, label="CV Macro F1"
)

plt.xscale("log")
plt.xlabel("C (log scale)")
plt.ylabel("Macro F1")
plt.title("Bias–Variance Tradeoff: RBF SVM")
plt.legend()
plt.grid(alpha=0.3)
plt.show()





# Fix C at the best value from the previous experiment
fixed_C = 5

# Explore gamma over several orders of magnitude
gamma_values = np.logspace(-4, 0, 10)

train_scores = []
cv_scores = []
cv_std = []



for gamma in gamma_values:

    model = clone(svm).set_params(
        model__C=fixed_C,
        model__gamma=gamma
    )

    results = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups,
        cv=cv,
        scoring="f1_macro",
        return_train_score=True,
        n_jobs=-1
    )

    train_scores.append(results["train_score"].mean())
    cv_scores.append(results["test_score"].mean())
    cv_std.append(results["test_score"].std())


# Visualization
plt.figure(figsize=(10, 6))

plt.plot(
    gamma_values, train_scores,
    marker="o", label="Training Macro F1"
)

plt.errorbar(
    gamma_values, cv_scores,
    yerr=cv_std,
    marker="o",
    capsize=4,
    label="CV Macro F1"
)

plt.xscale("log")
plt.xlabel("Gamma (log scale)")
plt.ylabel("Macro F1")
plt.title(f"Bias–Variance Tradeoff: RBF SVM (C={fixed_C})")

plt.legend()
plt.grid(alpha=0.3)
plt.show()