# ০৩. Agglomerative Hierarchical Clustering (Task 4)

## পদ্ধতি
* **Agglomerative (bottom-up):** শুরুতে প্রতিটি customer আলাদা cluster; প্রতি ধাপে সবচেয়ে কাছের দুটি cluster merge হয়, যতক্ষণ না একটিই cluster থাকে। মোট 439 টি merge।
* **Ward's linkage (`method='ward'`):** যে দুটি cluster merge করলে মোট within-cluster variance (sum of squared errors) সবচেয়ে কম বাড়ে, সেগুলোকে merge করা হয়। এটা compact, প্রায় সমান আকারের cluster দেয়।
* SciPy-র `linkage()` দিয়ে linkage matrix `Z` তৈরি; প্রতিটি row = (cluster a, cluster b, merge distance, নতুন cluster-এর size)।

## Dendrogram
* `figures/dendrogram_full.png` — 440 জন customer-এর পূর্ণ dendrogram।
* `figures/dendrogram_cut.png` — শেষ 30 টি merge (truncated), নির্বাচিত cut line সহ।

## Cluster সংখ্যা নির্বাচন
নিয়ম: dendrogram-এ সবচেয়ে লম্বা vertical দূরত্ব খোঁজা, যেটা কোনো horizontal merge line দ্বারা কাটা পড়ে না; সেখানে horizontal cut দিলে যতগুলো vertical line কাটে, ততগুলো cluster।

| k | উপরের merge height | নিচের merge height | Vertical gap |
|---|---|---|---|
| 2 | 35.233 | 24.452 | **10.780** |
| 3 | 24.452 | 20.468 | 3.985 |
| 4 | 20.468 | 16.473 | 3.995 |
| 5 | 16.473 | 15.085 | 1.388 |
| 6 | 15.085 | 13.854 | 1.231 |

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.2585 | 0.2547 | 0.2021 | 0.2025 | 0.1707 |

* কঠোরভাবে সবচেয়ে বড় gap নিলে k = 2 (মূলত Horeca বনাম Retail)।
* **নির্বাচিত k = 3**। যুক্তি:
  * k = 2-এর পরে পরবর্তী gap-গুলোর মধ্যে k = 3 (3.985) ও k = 4 (3.995) কার্যত সমান এবং বাকি সব gap-এর তুলনায় অনেক বড় (≈1.2–2.3)। এই "tie"-এর মধ্যে k = 3 সহজতর (কম cluster) এবং এর silhouette অনেক বেশি (0.255 বনাম 0.202)।
  * k = 3-এর silhouette প্রায় k = 2-এর সমান (0.255 বনাম 0.259), কিন্তু অতিরিক্ত একটি ব্যবসায়িকভাবে অর্থবহ segment (ছোট specialty store) আলাদা হয়।
  * Assignment-এর Task 7 table-ও তিনটি cluster (0, 1, 2) ধরে বানানো।
* Cut height = (24.452 + 20.468) / 2 ≈ **22.46**।
* এরপর `AgglomerativeClustering(n_clusters=3, linkage='ward')` fit করা হয়েছে → cluster size: **0: 262, 1: 53, 2: 125**; silhouette = 0.2547।
