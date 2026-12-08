# Wholesale Customers — Hierarchical ও DBSCAN Clustering (ডকুমেন্টেশন)

এই ফোল্ডারে assignment-এর সব ব্যাখ্যা সহজ বাংলায় (technical term English-এ)। Notebook-এ শুধু code আছে।

## ডকুমেন্টগুলো

| ফাইল | বিষয় |
|---|---|
| [01_dataset_and_eda.md](01_dataset_and_eda.md) | Dataset, Task 1–2 (Load ও EDA) |
| [02_preprocessing.md](02_preprocessing.md) | Task 3 — Feature selection, log transform, scaling |
| [03_hierarchical_clustering.md](03_hierarchical_clustering.md) | Task 4 — Ward linkage, dendrogram ও cluster সংখ্যা নির্বাচন |
| [04_dbscan_clustering.md](04_dbscan_clustering.md) | Task 5 — DBSCAN parameter পরীক্ষা ও নির্বাচন |
| [05_visualization_analysis_conclusion.md](05_visualization_analysis_conclusion.md) | Task 6–7 — PCA visualization, segment profile ও Conclusion |

## প্রজেক্ট স্ট্রাকচার

```
wholesale-customers-hierarchical-dbscan-clustering/
├── data/Wholesale customers data.csv          # Kaggle (binovi/wholesale-customers-data-set)
├── wholesale_customers_clustering.ipynb       # মূল notebook (output সহ)
├── scripts/wholesale_customers_clustering.py  # notebook-এর .py export
├── figures/                                   # plot, result CSV ও cluster label সহ dataset
├── docs/                                      # এই ডকুমেন্টেশন
└── report/                                    # LaTeX report ও PDF
```

## কীভাবে চালাবেন
* **Colab:** "Open in Colab" badge → *Runtime → Run all* (data GitHub থেকে লোড হয়)।
* **লোকাল:** `pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter` → notebook চালান।
* Hierarchical clustering ও DBSCAN deterministic, তাই result সবসময় একই।

## এক নজরে ফলাফল
* **Hierarchical (Ward):** k = 3 — HoReCa (262), Small specialty stores (53), Retail supermarkets (125); silhouette 0.255।
* **DBSCAN:** eps = 1.5, min_samples = 10 → 1 টি dense core cluster (392) + 48 টি noise point (10.9%)।
