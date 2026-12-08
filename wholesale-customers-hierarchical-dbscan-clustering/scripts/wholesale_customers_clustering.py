#!/usr/bin/env python
# coding: utf-8

# # Hierarchical & DBSCAN Clustering Using the Wholesale Customers Dataset
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahsanulhoqueabir/data-mining/blob/dev/wholesale-customers-hierarchical-dbscan-clustering/wholesale_customers_clustering.ipynb)

# ## 0. Setup

# In[1]:


import os, urllib.parse, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")


# ## Task 1: Load the Dataset

# In[2]:


DATA_FILE = "Wholesale customers data.csv"
RAW_URL = "https://raw.githubusercontent.com/ahsanulhoqueabir/data-mining/dev/wholesale-customers-hierarchical-dbscan-clustering/data/"
local_path = os.path.join("data", DATA_FILE)
df = pd.read_csv(local_path if os.path.exists(local_path) else RAW_URL + urllib.parse.quote(DATA_FILE))

print("Number of samples  :", df.shape[0])
print("Number of features :", df.shape[1])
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
print("\nDuplicate rows:", df.duplicated().sum())


# In[7]:


SPEND = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
fig, axes = plt.subplots(2, 6, figsize=(24, 8))
for i, col in enumerate(SPEND):
    sns.histplot(df[col], bins=30, kde=True, color="#4C72B0", ax=axes[0, i])
    axes[0, i].set_title(f"{col} (skew = {df[col].skew():.2f})")
    sns.boxplot(y=df[col], color="#DD8452", ax=axes[1, i])
    axes[1, i].set_title(f"{col} boxplot")
plt.tight_layout()
save_fig("spending_distributions.png"); plt.show()


# In[8]:


# count of IQR outliers per feature
q1, q3 = df[SPEND].quantile(0.25), df[SPEND].quantile(0.75)
iqr = q3 - q1
outliers = ((df[SPEND] < q1 - 1.5 * iqr) | (df[SPEND] > q3 + 1.5 * iqr)).sum()
pd.DataFrame({"skewness": df[SPEND].skew().round(2), "IQR outliers": outliers}).T


# In[9]:


plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="Grocery", y="Detergents_Paper", hue=df["Channel"].map({1: "Horeca (1)", 2: "Retail (2)"}),
                palette=["#4C72B0", "#C44E52"], alpha=0.75)
r = df["Grocery"].corr(df["Detergents_Paper"])
plt.title(f"Grocery vs. Detergents_Paper (Pearson r = {r:.2f})"); plt.legend(title="Channel")
save_fig("grocery_vs_detergents.png"); plt.show()


# In[10]:


plt.figure(figsize=(7, 5.5))
sns.heatmap(df[SPEND].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation between spending features")
save_fig("spending_correlation.png"); plt.show()


# ## Task 3: Data Preprocessing

# In[11]:


# cluster only on the six spending features (exclude Channel and Region)
X = df[SPEND].copy()
X_log = np.log1p(X)
X_scaled = StandardScaler().fit_transform(X_log)
X_scaled_df = pd.DataFrame(X_scaled, columns=SPEND)

pd.DataFrame({"skew (raw)": X.skew(), "skew (log1p)": X_log.skew(),
              "mean (scaled)": X_scaled_df.mean(), "std (scaled)": X_scaled_df.std(ddof=0)}).round(3).T


# In[12]:


fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.boxplot(data=X, ax=axes[0], palette="Set2"); axes[0].set_title("Raw spending (monetary units)")
sns.boxplot(data=X_scaled_df, ax=axes[1], palette="Set2"); axes[1].set_title("After log1p + StandardScaler")
for ax in axes: ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
save_fig("before_after_preprocessing.png"); plt.show()


# ## Task 4: Hierarchical Clustering & Dendrogram

# In[13]:


Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(18, 7))
dendrogram(Z, no_labels=True, color_threshold=None)
plt.title("Dendrogram (Ward linkage) of 440 wholesale customers")
plt.xlabel("Customers"); plt.ylabel("Ward distance")
save_fig("dendrogram_full.png"); plt.show()


# In[14]:


# vertical gap for each possible cut (k clusters) among the top merges
heights = Z[:, 2][::-1][:11]
gaps = pd.DataFrame({"k": range(2, 12), "upper_merge": heights[:-1].round(3), "lower_merge": heights[1:].round(3),
                     "vertical_gap": (heights[:-1] - heights[1:]).round(3)}).set_index("k")
gaps.to_csv(os.path.join(FIG_DIR, "dendrogram_gaps.csv"))
gaps.head(8)


# In[15]:


k_largest_gap = int(gaps["vertical_gap"].idxmax())
print("k with the largest vertical gap:", k_largest_gap)
# selected k = 3 (gaps for k=3 and k=4 tie at ~4.0; k=3 has higher silhouette)
k_opt = 3
cut_height = (gaps.loc[k_opt, "upper_merge"] + gaps.loc[k_opt, "lower_merge"]) / 2
print(f"Selected k = {k_opt}, cut height = {cut_height:.2f}")


# In[16]:


plt.figure(figsize=(14, 6))
dendrogram(Z, truncate_mode="lastp", p=30, show_leaf_counts=True, leaf_rotation=90, color_threshold=cut_height)
plt.axhline(cut_height, color="red", ls="--", label=f"Cut at {cut_height:.2f} -> k = {k_opt}")
plt.title("Truncated dendrogram (last 30 merges) with the optimal cut")
plt.xlabel("Cluster (size)"); plt.ylabel("Ward distance"); plt.legend()
save_fig("dendrogram_cut.png"); plt.show()


# In[17]:


agg = AgglomerativeClustering(n_clusters=k_opt, linkage="ward")
hc_labels = agg.fit_predict(X_scaled)
print("Cluster sizes:", pd.Series(hc_labels).value_counts().sort_index().to_dict())
print(f"Silhouette score (k={k_opt}): {silhouette_score(X_scaled, hc_labels):.4f}")


# In[18]:


# silhouette for alternative cuts (reference only)
sil = pd.DataFrame([{"k": k, "silhouette": round(silhouette_score(X_scaled, fcluster(Z, k, "maxclust")), 4)}
                    for k in range(2, 7)]).set_index("k").T
sil


# ## Task 5: DBSCAN Clustering

# In[19]:


# k-distance plot to guide eps (k = min_samples)
fig, ax = plt.subplots(figsize=(8, 5))
for k in [5, 10]:
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X_scaled).kneighbors(X_scaled)
    ax.plot(np.sort(dist[:, -1]), label=f"k = {k}")
for e in [1.0, 1.5, 2.0]:
    ax.axhline(e, ls=":", color="grey")
ax.set_xlabel("Points sorted by distance"); ax.set_ylabel("Distance to k-th nearest neighbour")
ax.set_title("k-distance plot"); ax.legend()
save_fig("k_distance.png"); plt.show()


# In[20]:


rows = []
for eps in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    for ms in [5, 10]:
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
        n_clusters = len(set(lab)) - (1 if -1 in lab else 0)
        mask = lab != -1
        sil_val = silhouette_score(X_scaled[mask], lab[mask]) if n_clusters >= 2 else np.nan
        rows.append({"eps": eps, "min_samples": ms, "clusters": n_clusters,
                     "noise_points": int((~mask).sum()), "noise_%": round((~mask).mean() * 100, 2),
                     "silhouette (non-noise)": round(sil_val, 4) if n_clusters >= 2 else np.nan,
                     "cluster_sizes": dict(pd.Series(lab[mask]).value_counts().sort_index())})
dbscan_grid = pd.DataFrame(rows)
dbscan_grid.to_csv(os.path.join(FIG_DIR, "dbscan_grid.csv"), index=False)
dbscan_grid


# In[21]:


BEST_EPS, BEST_MS = 1.5, 10
db_labels = DBSCAN(eps=BEST_EPS, min_samples=BEST_MS).fit_predict(X_scaled)
print(f"Selected DBSCAN: eps={BEST_EPS}, min_samples={BEST_MS}")
print("Label counts:", pd.Series(db_labels).value_counts().sort_index().to_dict())

df["HC_Cluster"] = hc_labels
df["DBSCAN_Cluster"] = db_labels
df.to_csv(os.path.join(FIG_DIR, "wholesale_with_clusters.csv"), index=False)
df.head()


# ## Task 6: Visualize the Clusters (PCA, 2 components)

# In[22]:


pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X_scaled)
print("Explained variance ratio:", pca.explained_variance_ratio_.round(4), "total:", pca.explained_variance_ratio_.sum().round(4))

fig, axes = plt.subplots(1, 2, figsize=(17, 7))
palette = sns.color_palette("tab10")
for c in sorted(set(hc_labels)):
    m = hc_labels == c
    axes[0].scatter(pcs[m, 0], pcs[m, 1], s=35, alpha=0.8, color=palette[c], label=f"Cluster {c} (n={m.sum()})")
axes[0].set_title(f"Agglomerative Hierarchical Clustering (Ward, k={k_opt})")
for c in sorted(set(db_labels)):
    m = db_labels == c
    if c == -1:
        axes[1].scatter(pcs[m, 0], pcs[m, 1], s=60, marker="x", color="black", label=f"Noise -1 (n={m.sum()})")
    else:
        axes[1].scatter(pcs[m, 0], pcs[m, 1], s=35, alpha=0.8, color=palette[c], label=f"Cluster {c} (n={m.sum()})")
axes[1].set_title(f"DBSCAN (eps={BEST_EPS}, min_samples={BEST_MS})")
for ax in axes:
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.legend(loc="best")
plt.tight_layout()
save_fig("pca_clusters.png"); plt.show()


# ## Task 7: Analyze the Clusters

# In[23]:


profile = df.groupby("HC_Cluster")[SPEND].mean().round(1)
profile.columns = [f"Avg {c}" for c in SPEND]
profile.index = [f"Cluster {i}" for i in profile.index]
profile["Customers"] = df["HC_Cluster"].value_counts().sort_index().values
profile["Avg Total"] = df[SPEND].sum(axis=1).groupby(df["HC_Cluster"]).mean().round(1).values
profile.to_csv(os.path.join(FIG_DIR, "hc_cluster_profile.csv"))
profile


# In[24]:


# channel mix per cluster (1 = Horeca, 2 = Retail)
channel_mix = pd.crosstab(df["HC_Cluster"], df["Channel"].map({1: "Horeca", 2: "Retail"}), normalize="index").mul(100).round(1)
channel_mix.index = [f"Cluster {i}" for i in channel_mix.index]
channel_mix.to_csv(os.path.join(FIG_DIR, "hc_channel_mix.csv"))
channel_mix


# In[25]:


share = df.groupby("HC_Cluster")[SPEND].mean()
share = share.div(share.sum(axis=1), axis=0) * 100
ax = share.plot.bar(stacked=True, figsize=(9, 5), colormap="Set2", rot=0)
ax.set_xticklabels([f"Cluster {i}" for i in share.index]); ax.set_ylabel("Share of average spend (%)")
ax.set_title("Spending mix per hierarchical cluster"); ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
save_fig("hc_spending_mix.png"); plt.show()


# In[26]:


db_profile = df.groupby("DBSCAN_Cluster")[SPEND].mean().round(1)
db_profile["Customers"] = df["DBSCAN_Cluster"].value_counts().sort_index().values
db_profile.to_csv(os.path.join(FIG_DIR, "dbscan_cluster_profile.csv"))
db_profile

