# ০১. Dataset ও Exploratory Data Analysis (Task 1–2)

## Dataset পরিচিতি
Kaggle-এর **Heart Disease Dataset** (`johnsmith88/heart-disease-dataset`, ফাইল `heart.csv`), যা UCI Heart Disease (Cleveland, Hungary, Switzerland, Long Beach V) data থেকে তৈরি। লক্ষ্য: রোগীর clinical ও demographic তথ্য থেকে `target` (0 = No Disease, 1 = Heart Disease) predict করা।

## Task 1: Load
* **Samples:** 1,025 (raw), **Features:** 13, **Target:** `target`
* সব column numeric (`oldpeak` float, বাকি int64)।

| Feature | অর্থ |
|---|---|
| age | বয়স (বছর) |
| sex | লিঙ্গ (1 = male, 0 = female) |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl (1/0) |
| restecg | Resting ECG ফলাফল (0–2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina (1/0) |
| oldpeak | Exercise-induced ST depression |
| slope | Peak exercise ST segment-এর slope (0–2) |
| ca | Fluoroscopy-তে রঙিন হওয়া major vessel সংখ্যা (0–4) |
| thal | Thalassemia টাইপ (0–3) |

## Task 2: Exploration

### Missing ও Duplicate
* কোনো missing value নেই।
* **গুরুত্বপূর্ণ:** 1,025 row-এর মধ্যে **723 টি exact duplicate** — unique record মাত্র **302 টি**। (Kaggle version-টি মূল ~303 রোগীর data বারবার কপি করে বানানো।)
* Duplicate রেখে দিলে একই রোগী train ও test দুই সেটেই পড়বে → model আসলে মুখস্থ করা উত্তর দেখে test হবে (**data leakage**), ফলে accuracy কৃত্রিমভাবে ~98–100% হয়। তাই সিদ্ধান্ত অনুযায়ী EDA-তে duplicate report করে **split-এর আগেই সেগুলো বাদ দেওয়া হয়েছে**। এরপর সব বিশ্লেষণ 302 টি unique record-এ।

### Class distribution
| target | সংখ্যা | শতাংশ |
|---|---|---|
| 0 — No Disease | 138 | 45.7% |
| 1 — Heart Disease | 164 | 54.3% |

Ratio 1.19 : 1 — dataset মোটামুটি **balanced**, তাই বিশেষ resampling লাগেনি; তবুও `stratify=y` দিয়ে split করা হয়েছে।

### Distribution plot (`figures/feature_distributions.png`)
`age`, `trestbps`, `chol`, `thalach`-এর histogram (target অনুযায়ী) ও boxplot:
* **age:** মূলত 40–65 বছর; এই dataset-এ target=1 গ্রুপের বয়স গড়ে একটু কম।
* **trestbps:** ~120–140 এ কেন্দ্রীভূত, কিছু উচ্চ outlier (>170)।
* **chol:** right-skewed, একটি চরম outlier (~564)।
* **thalach:** target=1 গ্রুপের maximum heart rate স্পষ্টভাবে বেশি — সবচেয়ে ভালো separation।

### Correlation heatmap (`figures/correlation_heatmap.png`)
Target-এর সাথে সবচেয়ে শক্তিশালী correlation (absolute):

| Feature | r |
|---|---|
| exang | −0.436 |
| cp | +0.432 |
| oldpeak | −0.429 |
| thalach | +0.420 |
| ca | −0.409 |
| slope | +0.344 |
| thal | −0.343 |

`chol` (−0.08) ও `fbs` (−0.03) প্রায় সম্পর্কহীন।

> **নোট:** এই Kaggle version-এ কিছু সম্পর্ক clinical intuition-এর উল্টো দেখায় (যেমন exang বা বেশি vessel `ca` থাকলে target=1 কম)। এটা এই dataset-এর পরিচিত label-coding বৈশিষ্ট্য। আমরা assignment অনুযায়ী `target=1`-কে "Heart Disease" ধরেছি এবং data-তে যা দেখা যায় সেটাই report করেছি।
