# ০২. Data Preprocessing (Task 3)

## ধাপসমূহ
1. **Feature selection:** `Channel` ও `Region` categorical identifier — এগুলো বাদ দেওয়া হয়েছে যাতে clustering শুধু **বার্ষিক খরচের আচরণ**-এর উপর হয়। ছয়টি continuous spending feature (Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen) হলো `X`। Channel পরে শুধু cluster যাচাই করতে ব্যবহার হয়েছে।
2. **Log transformation:** `np.log1p(x) = log(1 + x)`। (`+1` রাখা হয় যাতে 0 থাকলেও সমস্যা না হয়।)
3. **StandardScaler:** log করা feature-গুলোকে mean 0 ও standard deviation 1-এ আনা।

| Feature | Skew (raw) | Skew (log1p) |
|---|---|---|
| Fresh | 2.56 | −1.58 |
| Milk | 4.05 | −0.22 |
| Grocery | 3.59 | −0.67 |
| Frozen | 5.91 | −0.35 |
| Detergents_Paper | 3.63 | −0.24 |
| Delicassen | 11.15 | −1.09 |

(`figures/before_after_preprocessing.png`-এ আগে-পরের boxplot।)

## কেন Euclidean distance-এর আগে log transform ও scaling দরকার?
* Hierarchical (Ward) ও DBSCAN দুটোই **Euclidean distance**-এর উপর নির্ভর করে: d = √Σ(xⱼ − x′ⱼ)²।
* **Scaling ছাড়া:** যে feature-এর মান ও variance বড় (যেমন Fresh, হাজার থেকে লাখ), distance প্রায় পুরোটাই সেটা দিয়ে নির্ধারিত হয়; Delicassen-এর মতো ছোট-scale feature-এর প্রায় কোনো ভূমিকা থাকে না। StandardScaler সব feature-কে সমান গুরুত্ব দেয়।
* **Log transform ছাড়া:** right-skewed data-তে অল্প কয়েকটি বিশাল client বাকি সবার থেকে অনেক দূরে থাকে। ফলে:
  * Ward linkage এই outlier-দের জন্য আলাদা ছোট cluster বানায় অথবা বড় cluster গুলোকে বিকৃত করে;
  * DBSCAN-এ একটিমাত্র `eps` সব জায়গায় কাজ করে না — ঘন অংশে সবাই এক cluster, ছড়ানো অংশে সবাই noise।
* Log transform বড় মানগুলোকে সংকুচিত করে, distribution-কে প্রায় symmetric করে এবং **আপেক্ষিক পার্থক্য** (যেমন 2 গুণ বেশি খরচ) কে গুরুত্ব দেয় — যা ব্যবসায়িকভাবেও বেশি অর্থবহ।
* লক্ষণীয়: scaler-এর আগে log করতে হয়; উল্টো করলে skew থেকেই যায়।
