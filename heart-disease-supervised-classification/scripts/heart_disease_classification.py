#!/usr/bin/env python
# coding: utf-8

# # Supervised Classification Using the Heart Disease Dataset
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/heart-disease-supervised-classification/heart_disease_classification.ipynb)

# ## 0. Setup

# In[1]:


import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay, classification_report)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
RANDOM_STATE = 42
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")


# ## Task 1: Load the Dataset

# In[2]:


DATA_FILE = "heart.csv"
RAW_URL = "https://raw.githubusercontent.com/ahsanulhoqueabir/data-mining/dev/heart-disease-supervised-classification/data/"
local_path = os.path.join("data", DATA_FILE)
df = pd.read_csv(local_path if os.path.exists(local_path) else RAW_URL + DATA_FILE)

print("Number of samples  :", df.shape[0])
print("Number of features :", df.shape[1] - 1, "(excluding 'target')")
print("Column names       :", list(df.columns))


# In[3]:


df.dtypes.astype(str).to_frame("dtype")


# ## Task 2: Data Exploration

# In[4]:


df.head()


# In[5]:


df.describe().T


# In[6]:


print("Missing values per column:")
print(df.isnull().sum().to_string())
n_dup = df.duplicated().sum()
print(f"\nDuplicate rows: {n_dup} of {len(df)}  ->  unique records: {len(df) - n_dup}")


# In[7]:


# remove exact duplicates to avoid train/test leakage
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)


# In[8]:


counts = df["target"].value_counts().sort_index()
print(counts.rename({0: "No Disease (0)", 1: "Heart Disease (1)"}).to_string())
print(f"Class ratio (1/0): {counts[1] / counts[0]:.2f}")

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x="target", palette=["#4C72B0", "#C44E52"], ax=ax)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())} ({p.get_height() / len(df) * 100:.1f}%)",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_xticklabels(["No Disease (0)", "Heart Disease (1)"])
ax.set_title("Target class distribution")
save_fig("target_distribution.png"); plt.show()


# In[9]:


dist_cols = {"age": "Age (years)", "trestbps": "Resting Blood Pressure (mm Hg)",
             "chol": "Serum Cholesterol (mg/dl)", "thalach": "Maximum Heart Rate Achieved"}
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for i, (col, label) in enumerate(dist_cols.items()):
    sns.histplot(data=df, x=col, hue="target", kde=True, bins=20, element="step",
                 palette=["#4C72B0", "#C44E52"], ax=axes[0, i])
    axes[0, i].set_title(f"Distribution of {col}"); axes[0, i].set_xlabel(label)
    sns.boxplot(data=df, x="target", y=col, palette=["#4C72B0", "#C44E52"], ax=axes[1, i])
    axes[1, i].set_title(f"{col} by target")
plt.tight_layout()
save_fig("feature_distributions.png"); plt.show()


# In[10]:


corr = df.corr(numeric_only=True)
plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
plt.title("Correlation heatmap")
save_fig("correlation_heatmap.png"); plt.show()


# In[11]:


target_corr = corr["target"].drop("target").sort_values()
plt.figure(figsize=(8, 5))
target_corr.plot.barh(color=["#C44E52" if v > 0 else "#4C72B0" for v in target_corr])
plt.title("Correlation of each feature with target"); plt.xlabel("Pearson r")
save_fig("target_correlation.png"); plt.show()
target_corr.sort_values(key=abs, ascending=False).round(3).to_frame("corr_with_target")


# ## Task 3: Data Preprocessing

# In[12]:


X = df.drop(columns="target")
y = df["target"]

# one-hot encode multi-category nominal features
nominal = ["cp", "restecg", "slope", "thal"]
X = pd.get_dummies(X, columns=nominal, dtype=int)
print("Encoded feature matrix:", X.shape)
print(list(X.columns))


# In[13]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

# fit scaler on training data only
scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
print("X_train:", X_train_s.shape, " X_test:", X_test_s.shape)
print("Train class balance:", y_train.value_counts().to_dict(), " Test:", y_test.value_counts().to_dict())


# ## Task 4: Train Baseline Classification Models

# In[14]:


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
}
preds = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    preds[name] = model.predict(X_test_s)
    print(f"{name:25s} first 10 test predictions: {preds[name][:10]}")


# ## Task 5: Hyperparameter Tuning (GridSearchCV, cv=5)

# In[15]:


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    {"n_estimators": [50, 100, 200, 300], "max_depth": [None, 3, 5, 7, 10], "min_samples_leaf": [1, 2, 4]},
    cv=cv, scoring="accuracy", n_jobs=-1)
rf_grid.fit(X_train_s, y_train)
print("Random Forest best params:", rf_grid.best_params_)
print(f"Random Forest best CV accuracy: {rf_grid.best_score_:.4f}")


# In[16]:


knn_grid = GridSearchCV(
    KNeighborsClassifier(),
    {"n_neighbors": list(range(1, 32, 2)), "metric": ["euclidean", "manhattan", "minkowski"],
     "weights": ["uniform", "distance"]},
    cv=cv, scoring="accuracy", n_jobs=-1)
knn_grid.fit(X_train_s, y_train)
print("KNN best params:", knn_grid.best_params_)
print(f"KNN best CV accuracy: {knn_grid.best_score_:.4f}")


# In[17]:


cv_scores = pd.DataFrame(knn_grid.cv_results_)
k_curve = cv_scores[(cv_scores.param_metric == knn_grid.best_params_["metric"]) &
                    (cv_scores.param_weights == knn_grid.best_params_["weights"])]
plt.figure(figsize=(8, 4))
plt.plot(k_curve.param_n_neighbors, k_curve.mean_test_score, "o-")
plt.xlabel("n_neighbors"); plt.ylabel("Mean 5-fold CV accuracy")
plt.title(f"KNN CV accuracy vs. k (metric={knn_grid.best_params_['metric']})")
save_fig("knn_cv_curve.png"); plt.show()

pd.DataFrame([
    {"Model": "Tuned Random Forest", "Best Params": str(rf_grid.best_params_), "CV Accuracy": round(rf_grid.best_score_, 4)},
    {"Model": "Tuned KNN", "Best Params": str(knn_grid.best_params_), "CV Accuracy": round(knn_grid.best_score_, 4)},
]).to_csv(os.path.join(FIG_DIR, "tuning_results.csv"), index=False)


# ## Task 6: Evaluate & Compare Models

# In[18]:


models["Tuned Random Forest"] = rf_grid.best_estimator_
models["Tuned KNN"] = knn_grid.best_estimator_

rows = []
for name, model in models.items():
    pred = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred), "F1-Score": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, proba)})
results = pd.DataFrame(rows).set_index("Model").round(4)
results.to_csv(os.path.join(FIG_DIR, "model_comparison.csv"))
results.style.highlight_max(axis=0, color="#c6efce").format("{:.4f}")


# In[19]:


# best model: highest F1-Score, ties broken by ROC-AUC
best_name = results.sort_values(["F1-Score", "ROC-AUC"], ascending=False).index[0]
best_model = models[best_name]
print("Best-performing model:", best_name)
print(classification_report(y_test, best_model.predict(X_test_s), target_names=["No Disease", "Heart Disease"]))


# In[20]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ConfusionMatrixDisplay(confusion_matrix(y_test, best_model.predict(X_test_s)),
                       display_labels=["No Disease", "Heart Disease"]).plot(cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title(f"Confusion Matrix: {best_name}")
fpr, tpr, _ = roc_curve(y_test, best_model.predict_proba(X_test_s)[:, 1])
axes[1].plot(fpr, tpr, lw=2, label=f"{best_name} (AUC = {results.loc[best_name, 'ROC-AUC']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].set_title(f"ROC Curve: {best_name}"); axes[1].legend(loc="lower right")
plt.tight_layout()
save_fig("best_model_cm_roc.png"); plt.show()


# In[21]:


plt.figure(figsize=(8, 6.5))
for name, model in models.items():
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test_s)[:, 1])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {results.loc[name, 'ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC curves: all models")
plt.legend(loc="lower right", fontsize=9)
save_fig("roc_all_models.png"); plt.show()


# In[22]:


# effect of scaling: same models trained on unscaled features
unscaled = []
for name, model in [("Logistic Regression", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
                    ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=5)),
                    ("Random Forest (Baseline)", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))]:
    model.fit(X_train, y_train)
    unscaled.append({"Model": name, "Accuracy (unscaled)": accuracy_score(y_test, model.predict(X_test)),
                     "Accuracy (scaled)": results.loc[name, "Accuracy"]})
scaling = pd.DataFrame(unscaled).set_index("Model").round(4)
scaling.to_csv(os.path.join(FIG_DIR, "scaling_effect.csv"))
scaling


# ## Task 7: Feature Importance Analysis

# In[23]:


rf_imp = pd.Series(models["Random Forest (Baseline)"].feature_importances_, index=X.columns).sort_values(ascending=False)
lr_coef = pd.Series(models["Logistic Regression"].coef_.ravel(), index=X.columns)
lr_top = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
top = rf_imp.head(10)[::-1]
axes[0].barh(top.index, top.values, color="#55A868")
axes[0].set_title("Top 10 features: Random Forest importance"); axes[0].set_xlabel("Mean decrease in impurity")
top = lr_top.head(10)[::-1]
axes[1].barh(top.index, top.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in top.values])
axes[1].set_title("Top 10 features: Logistic Regression coefficients"); axes[1].set_xlabel("Coefficient (scaled features)")
plt.tight_layout()
save_fig("feature_importance.png"); plt.show()

imp_table = pd.DataFrame({"RF feature": rf_imp.head(10).index, "RF importance": rf_imp.head(10).values.round(4),
                          "LR feature": lr_top.head(10).index, "LR coefficient": lr_top.head(10).values.round(4)},
                         index=range(1, 11))
imp_table.to_csv(os.path.join(FIG_DIR, "feature_importance.csv"))
imp_table

