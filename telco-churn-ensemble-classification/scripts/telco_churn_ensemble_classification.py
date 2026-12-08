#!/usr/bin/env python
# coding: utf-8

# # Ensemble Classification Using the Telco Customer Churn Dataset
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/telco-churn-ensemble-classification/telco_churn_ensemble_classification.ipynb)

# ## 0. Setup

# In[1]:


# install xgboost if missing (Colab)
try:
    import xgboost  # noqa: F401
except ImportError:
    get_ipython().system('pip install -q xgboost')


# In[2]:


import os, time, urllib.parse, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 50)
RANDOM_STATE = 42
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")


# ## Task 1: Load the Dataset

# In[3]:


DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_URL = ("https://raw.githubusercontent.com/ahsanulhoqueabir/data-mining/dev/"
           "telco-churn-ensemble-classification/data/")
local_path = os.path.join("data", DATA_FILE)
data_path = local_path if os.path.exists(local_path) else RAW_URL + urllib.parse.quote(DATA_FILE)

df = pd.read_csv(data_path)
print("Loaded from        :", data_path)
print("Number of samples  :", df.shape[0])
print("Number of features :", df.shape[1] - 1, "(excluding the target 'Churn')")
print("Number of columns  :", df.shape[1])


# In[4]:


print("Feature / column names:")
print(list(df.columns))


# In[5]:


print("Data types of the features:")
df.dtypes.astype(str).to_frame("dtype")


# ## Task 2: Data Exploration

# In[6]:


# First five rows
df.head()


# In[7]:


# Descriptive statistics of the numerical columns
df.describe()


# In[8]:


# Descriptive statistics of the categorical (object) columns
df.describe(include="object").T


# In[9]:


# Missing values (NaN) per column
missing = df.isnull().sum()
print("Total NaN values:", missing.sum())
missing.to_frame("missing_values").T


# In[10]:


# Hidden whitespace strings: TotalCharges is stored as text and contains ' ' for some customers
blank_mask = df["TotalCharges"].astype(str).str.strip() == ""
print("Blank / whitespace-only TotalCharges entries:", blank_mask.sum())
df.loc[blank_mask, ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]


# In[11]:


# Duplicate records
print("Fully duplicated rows             :", df.duplicated().sum())
print("Duplicated rows ignoring customerID:", df.drop(columns="customerID").duplicated().sum())
print("Unique customerIDs                :", df["customerID"].nunique(), "of", len(df))


# In[12]:


# Class distribution of the target and churn rate
counts = df["Churn"].value_counts()
churn_rate = counts["Yes"] / counts.sum() * 100
print(counts.to_string())
print(f"\nChurn rate: {churn_rate:.2f}%  ->  imbalance ratio No:Yes = {counts['No']/counts['Yes']:.2f}:1")

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x="Churn", order=["No", "Yes"], palette=["#4C72B0", "#DD8452"], ax=ax)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height()/len(df)*100:.1f}%)",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_title("Target class distribution (Churn)")
ax.set_ylim(0, counts.max() * 1.18)
save_fig("churn_distribution.png"); plt.show()


# In[13]:


# Distributions of tenure, MonthlyCharges and TotalCharges (histogram + boxplot, split by churn)
eda = df.copy()
eda["TotalCharges"] = pd.to_numeric(eda["TotalCharges"], errors="coerce")
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
labels = {"tenure": "tenure (months with the company)", "MonthlyCharges": "MonthlyCharges ($)",
          "TotalCharges": "TotalCharges ($)"}

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, col in enumerate(num_cols):
    sns.histplot(data=eda, x=col, hue="Churn", kde=True, bins=30, element="step",
                 palette=["#4C72B0", "#DD8452"], ax=axes[0, i])
    axes[0, i].set_title(f"Distribution of {col}")
    axes[0, i].set_xlabel(labels[col])
    sns.boxplot(data=eda, x="Churn", y=col, palette=["#4C72B0", "#DD8452"], ax=axes[1, i])
    axes[1, i].set_title(f"{col} by Churn")
plt.tight_layout()
save_fig("numeric_distributions.png"); plt.show()


# In[14]:


eda[num_cols].skew().to_frame("skewness").T


# In[15]:


# Grouped bar charts: churn rate across Contract type and InternetService
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, ["Contract", "InternetService"]):
    rates = (pd.crosstab(df[col], df["Churn"], normalize="index") * 100).reset_index()
    long = rates.melt(id_vars=col, var_name="Churn", value_name="Percentage")
    sns.barplot(data=long, x=col, y="Percentage", hue="Churn", hue_order=["No", "Yes"],
                palette=["#4C72B0", "#DD8452"], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", fontsize=9)
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Customers (%)")
    ax.set_ylim(0, 110)
plt.tight_layout()
save_fig("churn_by_contract_internet.png"); plt.show()

for col in ["Contract", "InternetService"]:
    print(f"Churn rate (%) by {col}:")
    print((pd.crosstab(df[col], df["Churn"], normalize="index")["Yes"] * 100).round(2).to_string(), "\n")


# ## Task 3: Data Preprocessing

# In[16]:


data = df.copy()

# 1) Drop the unique identifier
data = data.drop(columns="customerID")

# 2) Convert TotalCharges to numeric; the blank strings become NaN
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
print("NaN in TotalCharges after conversion:", data["TotalCharges"].isna().sum())
print("Tenure of those customers:", data.loc[data["TotalCharges"].isna(), "tenure"].unique())


# In[17]:


data["TotalCharges"] = data["TotalCharges"].fillna(0)

# 3) Encode the binary target: No -> 0, Yes -> 1
data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})

# 4) One-hot encode categorical predictors (drop_first=True avoids redundant dummy columns)
X = data.drop(columns="Churn")
y = data["Churn"]
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
print("Categorical predictors encoded:", cat_cols)
X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=int)
print("Feature matrix shape after encoding:", X.shape)


# In[18]:


# 5) Stratified 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print("X_train:", X_train.shape, " X_test:", X_test.shape)
print(f"Churn rate  train: {y_train.mean()*100:.2f}%   test: {y_test.mean()*100:.2f}%")


# ## Task 4: Single Baseline Model and Bagging Ensemble

# In[19]:


fitted = {}      # model name -> fitted estimator
train_time = {}  # model name -> training time in seconds

def fit_model(name, model):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time[name] = time.perf_counter() - start
    fitted[name] = model
    return model

fit_model("Decision Tree (Baseline)", DecisionTreeClassifier(random_state=RANDOM_STATE))
fit_model("Bagging Classifier", BaggingClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))
fit_model("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))

def train_test_acc(names):
    rows = []
    for n in names:
        m = fitted[n]
        tr, te = accuracy_score(y_train, m.predict(X_train)), accuracy_score(y_test, m.predict(X_test))
        rows.append({"Model": n, "Train Accuracy": tr, "Test Accuracy": te, "Gap (Train-Test)": tr - te})
    return pd.DataFrame(rows).set_index("Model").round(4)

bagging_acc = train_test_acc(["Decision Tree (Baseline)", "Bagging Classifier", "Random Forest"])
bagging_acc


# In[20]:


ax = bagging_acc[["Train Accuracy", "Test Accuracy"]].plot.bar(figsize=(8, 4.5), rot=0,
                                                               color=["#4C72B0", "#DD8452"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=9)
ax.set_ylim(0.6, 1.05); ax.set_ylabel("Accuracy")
ax.set_title("Training vs. testing accuracy: single tree vs. bagging")
save_fig("bagging_train_vs_test.png"); plt.show()


# ## Task 5: Boosting Ensembles

# In[21]:


fit_model("AdaBoost", AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE))
fit_model("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                          max_depth=3, random_state=RANDOM_STATE))
train_test_acc(["AdaBoost", "Gradient Boosting"])


# ### Optional bonus: XGBoost and HistGradientBoostingClassifier (training speed and accuracy)

# In[22]:


fit_model("XGBoost", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                   eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1))
fit_model("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1,
                                                                 random_state=RANDOM_STATE))
bonus = train_test_acc(["Gradient Boosting", "XGBoost", "HistGradientBoosting"])
bonus["Training Time (s)"] = [round(train_time[n], 3) for n in bonus.index]
bonus


# ## Task 6: Voting and Stacking Classifiers

# In[23]:


def base_learners():
    return [
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("gb", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                          random_state=RANDOM_STATE)),
    ]

voting = fit_model("Soft Voting Ensemble", VotingClassifier(estimators=base_learners(), voting="soft", n_jobs=-1))
stacking = fit_model("Stacking Ensemble", StackingClassifier(
    estimators=base_learners(),
    final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    stack_method="predict_proba", cv=5, n_jobs=-1))

# Probability predictions on X_test
proba_vote = voting.predict_proba(X_test)[:, 1]
proba_stack = stacking.predict_proba(X_test)[:, 1]
print("First 10 churn probabilities (Soft Voting):", np.round(proba_vote[:10], 3))
print("First 10 churn probabilities (Stacking)   :", np.round(proba_stack[:10], 3))
print("Stacking meta-learner weights (lr, rf, gb):", np.round(stacking.final_estimator_.coef_.ravel(), 3))


# ## Task 7: Evaluate and Compare All Models

# In[24]:


def evaluate(name):
    m = fitted[name]
    pred = m.predict(X_test)
    proba = m.predict_proba(X_test)[:, 1]
    return {"Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-Score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba)}

main_models = ["Decision Tree (Baseline)", "Bagging Classifier", "Random Forest", "AdaBoost",
               "Gradient Boosting", "Soft Voting Ensemble", "Stacking Ensemble"]
results = pd.DataFrame([evaluate(n) for n in main_models]).set_index("Model").round(4)
results.style.highlight_max(axis=0, color="#c6efce").format("{:.4f}")


# In[25]:


# Bonus models evaluated the same way (kept separate from the main comparison table)
bonus_results = pd.DataFrame([evaluate(n) for n in ["XGBoost", "HistGradientBoosting"]]).set_index("Model").round(4)
bonus_results


# In[26]:


# Save the results for the report
results.to_csv(os.path.join(FIG_DIR, "model_comparison.csv"))
pd.concat([bagging_acc, train_test_acc(main_models[3:] + ["XGBoost", "HistGradientBoosting"])]) \
  .assign(**{"Training Time (s)": lambda d: [round(train_time[n], 3) for n in d.index]}) \
  .to_csv(os.path.join(FIG_DIR, "train_test_accuracy.csv"))
bonus_results.to_csv(os.path.join(FIG_DIR, "bonus_comparison.csv"))


# In[27]:


# Metric comparison bar chart
ax = results.plot.bar(figsize=(13, 5), rot=15, width=0.8, colormap="tab10")
ax.set_ylim(0.4, 0.9); ax.set_ylabel("Score"); ax.set_title("Test-set metrics of all models")
ax.legend(loc="upper left", ncol=5)
save_fig("metric_comparison.png"); plt.show()


# In[28]:


# Overlaid ROC curves of all models on one figure
plt.figure(figsize=(8, 7))
for name in main_models:
    fpr, tpr, _ = roc_curve(y_test, fitted[name].predict_proba(X_test)[:, 1])
    style = "--" if name in ("Soft Voting Ensemble", "Stacking Ensemble") else "-"
    plt.plot(fpr, tpr, style, lw=2, label=f"{name} (AUC = {results.loc[name, 'ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k:", lw=1, label="Random guess (AUC = 0.500)")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curves: single tree vs. ensemble models")
plt.legend(loc="lower right", fontsize=9)
save_fig("roc_curves.png"); plt.show()


# In[29]:


# Top 10 most important features: Gradient Boosting and Random Forest
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
importances = {}
for ax, name, color in zip(axes, ["Gradient Boosting", "Random Forest"], ["#55A868", "#4C72B0"]):
    imp = pd.Series(fitted[name].feature_importances_, index=X.columns).sort_values(ascending=False)
    importances[name] = imp
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color=color)
    for i, v in enumerate(top.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
    ax.set_title(f"Top 10 feature importances: {name}")
    ax.set_xlabel("Mean decrease in impurity")
plt.tight_layout()
save_fig("feature_importance.png"); plt.show()

pd.DataFrame({n: importances[n].head(10).index for n in importances},
             index=range(1, 11)).rename_axis("Rank")


# In[30]:


# Business use: rank test customers by predicted churn probability (Stacking ensemble)
risk = X_test[["tenure", "MonthlyCharges"]].copy()
risk["Contract_month_to_month"] = ((X_test["Contract_One year"] == 0) & (X_test["Contract_Two year"] == 0)).astype(int)
risk["churn_probability"] = proba_stack
risk["actual_churn"] = y_test.values
risk["risk_tier"] = pd.cut(risk["churn_probability"], [0, 0.3, 0.6, 1.0],
                           labels=["Low", "Medium", "High"], include_lowest=True)
tiers = risk.groupby("risk_tier", observed=True).agg(customers=("actual_churn", "size"),
                                                     actual_churn_rate=("actual_churn", "mean")).round(3)
tiers.to_csv(os.path.join(FIG_DIR, "risk_tiers.csv"))
print(tiers, "\n")
risk.sort_values("churn_probability", ascending=False).head(10)

