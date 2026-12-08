# ০৫. Visualization, Cluster Analysis ও Conclusion (Task 6–7)

## Task 6: PCA দিয়ে 2D visualization
* ছয়টি scaled feature-কে `PCA(n_components=2)` দিয়ে দুটি principal component-এ নামানো হয়েছে — **শুধু ছবি আঁকার জন্য**; clustering হয়েছে পূর্ণ 6-dimension-এ।
* PC1 ব্যাখ্যা করে 44.1% variance, PC2 27.2% — মোট **71.3%**।
* `figures/pca_clusters.png`:
  * **Plot 1 (Hierarchical):** Cluster 0 (নীল) বাম দিকে, Cluster 2 (সবুজ) ডান দিকে — PC1 মূলত Grocery/Milk/Detergents অক্ষ। Cluster 1 (কমলা) নিচের দিকে (PC2 কম) — কম Fresh/Frozen/Delicassen খরচের গ্রুপ।
  * **Plot 2 (DBSCAN):** কেন্দ্রের ঘন মেঘ = Cluster 0; চারপাশের প্রান্তিক point গুলো কালো "×" (noise −1)।

## Task 7: Hierarchical cluster-এর গড় বার্ষিক খরচ (original monetary unit)

| Cluster | Avg Fresh | Avg Milk | Avg Grocery | Avg Frozen | Avg Detergents_Paper | Avg Delicassen | Customer | Horeca % | Retail % |
|---|---|---|---|---|---|---|---|---|---|
| Cluster 0 | **15,016.1** | 3,389.9 | 3,674.0 | **4,187.9** | 616.8 | 1,552.8 | 262 | 95.8 | 4.2 |
| Cluster 1 | 3,914.0 | 5,223.0 | 8,657.9 | 1,198.4 | 3,474.1 | 190.5 | 53 | 50.9 | 49.1 |
| Cluster 2 | 9,107.8 | **11,083.0** | **16,616.9** | 1,527.3 | **7,377.0** | **2,032.2** | 125 | 16.0 | 84.0 |

### Segment profile
* **Cluster 0 — Hotels/Restaurants/Cafés (HoReCa):** Fresh ও Frozen-এ সবচেয়ে বেশি খরচ, কিন্তু Grocery, Milk, Detergents_Paper কম। 96% client-ই Horeca channel-এর। রান্নার জন্য কাঁচা ও হিমায়িত খাদ্য কেনে। সবচেয়ে বড় segment (262)।
* **Cluster 2 — Retail Supermarkets / Grocery stores:** Grocery, Milk, Detergents_Paper ও Delicassen-এ সর্বোচ্চ খরচ এবং মোট গড় খরচও সবচেয়ে বেশি (~47,744 m.u.)। 84% Retail channel। দোকানের তাকে বিক্রির জন্য প্যাকেটজাত পণ্য কেনে।
* **Cluster 1 — Small Specialty / Convenience stores:** মোট খরচ সবচেয়ে কম (~22,658 m.u.), Fresh, Frozen ও বিশেষত Delicassen (190) প্রায় নেই; খরচের বেশিরভাগ Grocery ও Detergents_Paper-এ। Channel প্রায় সমান ভাগ (51/49) — ছোট দোকান, ক্যাফে বা কিয়স্ক যারা সীমিত, শুকনো/প্যাকেটজাত পণ্য কেনে।

## Conclusion
1. **Skewed data-তে দুই পদ্ধতির পারফরম্যান্স:** Log transform + scaling ছাড়া দুটোই outlier দ্বারা নিয়ন্ত্রিত হতো। Preprocessing-এর পর **Ward hierarchical clustering** ব্যবসায়িকভাবে পরিষ্কার segment দিয়েছে, যা প্রকৃত Channel-এর সাথে ভালোভাবে মেলে (Cluster 0: 96% Horeca, Cluster 2: 84% Retail)। **DBSCAN** একটানা ঘনত্বের এই data-তে আলাদা segment খুঁজে পায়নি; বরং এটা একটি core market ও 10.9% অস্বাভাবিক client আলাদা করেছে — অর্থাৎ এটা segmentation-এর চেয়ে **anomaly detection**-এ বেশি কার্যকর।
2. **Cluster সংখ্যা ও parameter-এর প্রভাব:** Dendrogram-এ সবচেয়ে বড় gap k = 2 নির্দেশ করে; পরের gap-গুলোর মধ্যে k = 3 ও k = 4 প্রায় সমান, এবং ব্যবসায়িক অর্থ ও silhouette (0.255) বিবেচনায় k = 3 নির্বাচিত। DBSCAN-এ eps ছোট হলে প্রায় সব point noise, বড় হলে সব এক cluster; min_samples বাড়লে noise বাড়ে। eps = 1.5, min_samples = 10 ভারসাম্যপূর্ণ (1 cluster, 10.9% noise)।
3. **Segment-এর বৈশিষ্ট্য:** HoReCa (Fresh/Frozen-নির্ভর), Retail supermarket (Grocery/Milk/Detergents-নির্ভর, সর্বোচ্চ মোট খরচ), এবং ছোট specialty store (কম খরচ, শুকনো পণ্য)।
4. **Distributor কীভাবে ব্যবহার করবে:**
   * **Inventory allocation:** HoReCa-কেন্দ্রিক এলাকায় cold-chain ও তাজা পণ্যের stock বাড়ানো; retail সাপ্লাইয়ের জন্য grocery, dairy ও detergent-এর বড় warehouse stock।
   * **Bulk discount tier:** সর্বোচ্চ খরচের Retail segment-কে volume-based discount ও দীর্ঘমেয়াদি contract; HoReCa-কে fresh/frozen পণ্যে নিয়মিত-ডেলিভারি bundle; ছোট store-কে ন্যূনতম-অর্ডার কম রেখে mixed-basket offer।
   * **Sales outreach:** প্রতিটি segment-এর জন্য আলাদা account manager ও প্রচারণা (যেমন HoReCa-কে delicatessen/frozen cross-sell, ছোট store-কে retail-এ বড় হওয়ার upsell)। DBSCAN-এর noise client গুলো (অস্বাভাবিক বড় বা অদ্ভুত অর্ডার) আলাদাভাবে key-account হিসেবে বা ঝুঁকি যাচাইয়ের জন্য দেখা উচিত।
