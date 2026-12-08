# Heart Disease — Supervised Classification (ডকুমেন্টেশন)

এই ফোল্ডারে assignment-এর সব ব্যাখ্যা সহজ বাংলায় লেখা (technical term English-এ)। Notebook-এ শুধু code আছে।

## ডকুমেন্টগুলো

| ফাইল | বিষয় |
|---|---|
| [01_dataset_and_eda.md](01_dataset_and_eda.md) | Dataset, Task 1–2 (Load, EDA, duplicate সমস্যা) |
| [02_preprocessing.md](02_preprocessing.md) | Task 3 — Encoding, split, StandardScaler ও data leakage |
| [03_models_and_tuning.md](03_models_and_tuning.md) | Task 4–5 — Logistic Regression, KNN, Random Forest ও GridSearchCV |
| [04_results_and_conclusion.md](04_results_and_conclusion.md) | Task 6–7 — Evaluation, Recall-এর গুরুত্ব, feature importance ও Conclusion |

## প্রজেক্ট স্ট্রাকচার

```
heart-disease-supervised-classification/
├── data/heart.csv                          # Kaggle (johnsmith88/heart-disease-dataset)
├── heart_disease_classification.ipynb      # মূল notebook (output সহ)
├── scripts/heart_disease_classification.py # notebook-এর .py export
├── figures/                                # plot ও result CSV
├── docs/                                   # এই ডকুমেন্টেশন
└── report/                                 # LaTeX report ও PDF
```

## কীভাবে চালাবেন
* **Colab:** notebook-এর "Open in Colab" badge → *Runtime → Run all*। Data GitHub থেকে স্বয়ংক্রিয়ভাবে লোড হয়।
* **লোকাল:** `pip install pandas numpy scikit-learn matplotlib seaborn jupyter` → notebook চালান।
* `random_state=42` ও fixed CV split থাকায় result reproducible।

## এক নজরে ফলাফল (de-duplicated data, test set = 61 জন)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.8197** | 0.8056 | **0.8788** | **0.8406** | **0.8972** |
| K-Nearest Neighbors | 0.7869 | 0.7778 | 0.8485 | 0.8116 | 0.8220 |
| Random Forest (Baseline) | 0.7541 | 0.7500 | 0.8182 | 0.7826 | 0.8777 |
| Tuned Random Forest | 0.8033 | 0.7838 | 0.8788 | 0.8286 | 0.8831 |
| Tuned KNN | **0.8197** | **0.8235** | 0.8485 | 0.8358 | 0.8804 |

Best model (F1 অনুযায়ী): **Logistic Regression**।
