# ০৪. DBSCAN Clustering (Task 5)

## পদ্ধতি
**DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** ঘনত্বের ভিত্তিতে cluster বানায়:
* **eps** — একটি point-এর "neighbourhood"-এর radius।
* **min_samples** — একটি point-কে **core point** হতে হলে তার eps-radius-এর মধ্যে ন্যূনতম কতগুলো point (নিজেসহ) থাকতে হবে।
* Core point গুলো এবং তাদের নাগালের মধ্যের point গুলো মিলে cluster; কোনো core point-এর নাগালে নেই এমন point = **noise (label −1)**।
* সুবিধা: cluster সংখ্যা আগে বলতে হয় না, যেকোনো আকারের cluster ধরতে পারে, outlier আলাদা করে।

## Parameter পরীক্ষা
k-distance plot (`figures/k_distance.png`) দেখে eps-এর পরিসর ঠিক করা হয়েছে, তারপর eps ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} × min_samples ∈ {5, 10} — মোট 12 টি combination:

| eps | min_samples | Cluster | Noise point | Noise % |
|---|---|---|---|---|
| 0.50 | 5 | 1 | 435 | 98.86 |
| 0.50 | 10 | 0 | 440 | 100.00 |
| 0.75 | 5 | 4 | 281 | 63.86 |
| 0.75 | 10 | 3 | 385 | 87.50 |
| 1.00 | 5 | 1 | 124 | 28.18 |
| 1.00 | 10 | 1 | 170 | 38.64 |
| 1.25 | 5 | 1 | 70 | 15.91 |
| 1.25 | 10 | 1 | 84 | 19.09 |
| **1.50** | **10** | **1** | **48** | **10.91** |
| 1.50 | 5 | 1 | 41 | 9.32 |
| 2.00 | 5 | 1 | 12 | 2.73 |
| 2.00 | 10 | 1 | 16 | 3.64 |

### পর্যবেক্ষণ
* **eps বাড়ালে** neighbourhood বড় হয় → বেশি point core/border হয় → noise কমে এবং cluster গুলো একসাথে মিশে যায়।
* **min_samples বাড়ালে** core হওয়ার শর্ত কঠিন হয় → একই eps-এ noise বাড়ে।
* এই data-তে log-scaled spending একটি একক ঘন "মেঘ" তৈরি করে, যার চারপাশে ছড়ানো outlier। Segment-গুলো আলাদা ঘন দ্বীপ নয়, বরং একটানা ঘনত্বের মধ্যে মিশে আছে। তাই প্রস্তাবিত eps (1.0–2.0)-এ DBSCAN সবসময় **একটি** cluster দেয়। একাধিক cluster শুধু eps = 0.75-এ আসে, কিন্তু তখন 64–88% point noise — ব্যবহারযোগ্য নয়।

## নির্বাচিত parameter: eps = 1.5, min_samples = 10
* ফলাফল: **1 টি core cluster (392 জন) + 48 টি noise (10.9%)**।
* এখানে DBSCAN মূলত একটি **outlier detector** হিসেবে কাজ করছে: core cluster = সাধারণ কেনাকাটার ধরন; noise = অস্বাভাবিক client (যেমন কোনো category-তে প্রায় শূন্য বা অতিরিক্ত বেশি খরচ)। Noise গ্রুপের গড় খরচ সব category-তে বেশি (যেমন Delicassen 2,757 বনাম 1,374)।
* noise ≈ 10% যুক্তিসঙ্গত — খুব কম হলে প্রকৃত outlier ধরা পড়ে না, খুব বেশি হলে সাধারণ client-ও বাদ পড়ে। min_samples = 10 (≥ 2 × dimension 6 এর কাছাকাছি) ঘনত্বের শর্তকে stable রাখে।
* দুই model-এর label (`HC_Cluster`, `DBSCAN_Cluster`) মূল dataset-এ যোগ করে `figures/wholesale_with_clusters.csv`-এ save করা হয়েছে।
