# ০১. Dataset ও Exploratory Data Analysis (Task 1–2)

## Dataset পরিচিতি

**Telco Customer Churn** (IBM Sample Data, Kaggle: `blastchar/telco-customer-churn`) একটি টেলিকম কোম্পানির customer-দের তথ্য। প্রতিটি row একজন customer। উদ্দেশ্য হলো `Churn` (customer গত মাসে সার্ভিস ছেড়ে দিয়েছে কিনা) predict করা।

## Task 1: Dataset Load

* `pd.read_csv()` দিয়ে CSV পড়া হয়েছে। লোকাল ফাইল না পেলে GitHub raw URL থেকে পড়ে, যাতে Colab-এ সরাসরি চলে।
* **Samples:** 7,043 টি
* **Columns:** 21 টি — এর মধ্যে 20 টি feature এবং 1 টি target (`Churn`)
* **Feature-এর ধরন:**
  * Demographic: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  * Account: `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  * Service: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  * Identifier: `customerID`
* **Data types:** `SeniorCitizen`, `tenure` → integer; `MonthlyCharges` → float; বাকি সব object/string। লক্ষণীয়: `TotalCharges` সংখ্যা হওয়ার কথা, কিন্তু string হিসেবে আছে — কারণ নিচে দেখুন।

## Task 2: Data Exploration

### Missing value, whitespace ও duplicate
* `isnull()` অনুযায়ী কোনো NaN নেই — কিন্তু এটা বিভ্রান্তিকর।
* `TotalCharges`-এ **11 টি** entry আছে যেগুলো শুধু space (`" "`)। এগুলো hidden missing value। এদের সবার `tenure = 0`, অর্থাৎ নতুন customer যাদের এখনো bill হয়নি।
* **Duplicate:** `customerID` সব unique (7,043 টি), তাই সত্যিকারের duplicate record নেই। ID বাদ দিলে 22 টি row একই রকম দেখায় — এরা আলাদা customer যাদের profile খুব সাধারণ (যেমন নতুন month-to-month customer), তাই রেখে দেওয়া হয়েছে।

### Class distribution (Class imbalance)
| Churn | সংখ্যা | শতাংশ |
|---|---|---|
| No | 5,174 | 73.46% |
| Yes | 1,869 | **26.54%** |

Churn rate ≈ 26.5%, ratio ≈ 2.77 : 1 — অর্থাৎ **moderately imbalanced**। তাই শুধু Accuracy দেখলে ভুল ধারণা হতে পারে (সবাইকে "No" বললেই 73% accuracy!)। এজন্য Precision, Recall, F1-Score ও ROC-AUC ও report করা হয়েছে।

### Numerical feature-এর distribution
`tenure`, `MonthlyCharges`, `TotalCharges` — প্রতিটির জন্য histogram (KDE সহ, churn অনুযায়ী রঙ) ও boxplot আঁকা হয়েছে (`figures/numeric_distributions.png`)।
* **tenure:** bimodal — অনেক নতুন customer (0–5 মাস) এবং অনেক পুরোনো (70+ মাস)। Churner-দের tenure অনেক কম।
* **MonthlyCharges:** Churner-দের monthly charge বেশি (প্রায় $70–$100 অঞ্চলে ঘন)।
* **TotalCharges:** right-skewed (skewness ≈ 0.96); churner-দের total কম কারণ তারা কম সময় ছিল।

### Contract ও InternetService অনুযায়ী churn rate (grouped bar chart)
| Contract | Churn rate |
|---|---|
| Month-to-month | **42.71%** |
| One year | 11.27% |
| Two year | 2.83% |

| InternetService | Churn rate |
|---|---|
| DSL | 18.96% |
| Fiber optic | **41.89%** |
| No | 7.40% |

**পর্যবেক্ষণ:** দীর্ঘমেয়াদি contract customer-কে ধরে রাখে; month-to-month customer-রা সবচেয়ে বেশি চলে যায়। Fiber optic ব্যবহারকারীদের churn বেশি — সম্ভবত দাম বেশি বা সার্ভিস-মান নিয়ে অসন্তুষ্টি।
