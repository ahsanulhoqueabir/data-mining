https://colab.research.google.com/drive/11eeb4EWgSIiVd2Namhm57ti6PWXs--oH?usp=sharing

# CSE-4107: Data Mining and Machine Learning — Assignments

**Student:** MD. Ahsanul Hoque Abir (B210305040) · **Instructor:** Dr. Md Manowarul Islam, Professor, Dept. of CSE, Jagannath University

| Assignment | Folder | Notebook (Colab) | Report |
|---|---|---|---|
| Supervised Classification — Heart Disease | [`heart-disease-supervised-classification`](heart-disease-supervised-classification) | [Open in Colab](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/heart-disease-supervised-classification/heart_disease_classification.ipynb) | [PDF](heart-disease-supervised-classification/report/heart_disease_classification_report.pdf) |
| Ensemble Classification — Telco Customer Churn | [`telco-churn-ensemble-classification`](telco-churn-ensemble-classification) | [Open in Colab](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/telco-churn-ensemble-classification/telco_churn_ensemble_classification.ipynb) | [PDF](telco-churn-ensemble-classification/report/telco_churn_ensemble_report.pdf) |
| Hierarchical & DBSCAN Clustering — Wholesale Customers | [`wholesale-customers-hierarchical-dbscan-clustering`](wholesale-customers-hierarchical-dbscan-clustering) | [Open in Colab](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/wholesale-customers-hierarchical-dbscan-clustering/wholesale_customers_clustering.ipynb) | [PDF](wholesale-customers-hierarchical-dbscan-clustering/report/wholesale_customers_clustering_report.pdf) |

Each assignment folder contains:

* `data/` — dataset downloaded from Kaggle
* `*.ipynb` — executed, Colab-friendly notebook (code only)
* `scripts/` — Python script exported from the notebook
* `figures/` — generated plots and result tables (CSV)
* `docs/` — explanation of the methodology and results (Bangla, technical terms in English)
* `report/` — LaTeX source (`.tex`) and compiled PDF report

Rebuild a report: `cd <assignment>/report && latexmk -pdf <name>.tex`
