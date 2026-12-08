# Telco Customer Churn — Ensemble Classification (ডকুমেন্টেশন)

এই ফোল্ডারে assignment-এর সব ব্যাখ্যা সহজ বাংলায় লেখা আছে (technical term গুলো English-এ রাখা হয়েছে)। Notebook-এ শুধু code আছে; কেন কী করা হয়েছে তার বিস্তারিত এখানে।

## ডকুমেন্টগুলো

| ফাইল | বিষয় |
|---|---|
| [01_dataset_and_eda.md](01_dataset_and_eda.md) | Dataset পরিচিতি, Task 1–2 (Load ও Exploratory Data Analysis) |
| [02_preprocessing.md](02_preprocessing.md) | Task 3 — Data Preprocessing ও feature scaling-এর ব্যাখ্যা |
| [03_models_and_methodology.md](03_models_and_methodology.md) | Task 4–6 — Decision Tree, Bagging, Random Forest, Boosting, Voting, Stacking |
| [04_results_and_conclusion.md](04_results_and_conclusion.md) | Task 7 — Evaluation, তুলনা, feature importance ও Conclusion |

## প্রজেক্ট স্ট্রাকচার

```
telco-churn-ensemble-classification/
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv   # Kaggle থেকে নামানো dataset
├── telco_churn_ensemble_classification.ipynb   # মূল notebook (output সহ)
├── scripts/telco_churn_ensemble_classification.py  # notebook-এর .py export
├── figures/                                    # notebook থেকে save হওয়া plot ও result CSV
├── docs/                                       # এই বাংলা ডকুমেন্টেশন
└── report/                                     # LaTeX report (.tex) ও PDF
```

## কীভাবে চালাবেন

* **Google Colab:** notebook-এর উপরের "Open in Colab" badge-এ ক্লিক করুন, তারপর *Runtime → Run all*। লোকাল `data/` ফোল্ডার না থাকলে notebook নিজেই GitHub থেকে CSV নামিয়ে নেয়। `xgboost` না থাকলে প্রথম cell সেটা install করে।
* **লোকাল:** `pip install pandas numpy scikit-learn matplotlib seaborn xgboost jupyter`, তারপর এই ফোল্ডারে বসে notebook খুলে Run all করুন।
* সব model-এ `random_state=42` দেওয়া, তাই result reproducible।

## এক নজরে ফলাফল

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree (Baseline) | 0.7260 | 0.4838 | 0.4786 | 0.4812 | 0.6465 |
| Bagging Classifier | 0.7821 | 0.6084 | 0.5027 | 0.5505 | 0.8180 |
| Random Forest | 0.7850 | 0.6179 | 0.4973 | 0.5511 | 0.8253 |
| AdaBoost | 0.7892 | 0.6546 | 0.4358 | 0.5233 | 0.8408 |
| Gradient Boosting | 0.7984 | 0.6552 | 0.5080 | 0.5723 | 0.8422 |
| Soft Voting Ensemble | **0.7999** | 0.6513 | **0.5294** | **0.5841** | 0.8437 |
| Stacking Ensemble | 0.7991 | 0.6512 | 0.5241 | 0.5807 | **0.8448** |

Single Decision Tree-এর তুলনায় প্রতিটি ensemble ভালো করেছে; সবচেয়ে ভালো হলো Voting ও Stacking ensemble।
