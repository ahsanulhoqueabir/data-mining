# ০১. Dataset ও Exploratory Data Analysis (Task 1–2)

## Dataset পরিচিতি
**Wholesale Customers** (UCI / Kaggle `binovi/wholesale-customers-data-set`) — পর্তুগালের একটি wholesale distributor-এর 440 জন client-এর বার্ষিক খরচ (monetary unit, m.u.)। এটা **unsupervised** সমস্যা: কোনো target নেই; লক্ষ্য হলো কেনাকাটার ধরন অনুযায়ী customer segment খুঁজে বের করা।

## Task 1: Load
* **Samples:** 440, **Features:** 8, সব column `int64`।

| Column | অর্থ |
|---|---|
| Channel | 1 = Horeca (Hotel/Restaurant/Café), 2 = Retail |
| Region | 1 = Lisbon, 2 = Oporto, 3 = Other |
| Fresh | তাজা পণ্যে বার্ষিক খরচ |
| Milk | দুগ্ধজাত পণ্য |
| Grocery | মুদি পণ্য |
| Frozen | হিমায়িত পণ্য |
| Detergents_Paper | ডিটারজেন্ট ও কাগজজাত পণ্য |
| Delicassen | Delicatessen (বিশেষ খাদ্যপণ্য) |

## Task 2: Exploration
* **Missing value:** নেই। **Duplicate row:** নেই।
* **Descriptive statistics:** প্রতিটি spending feature-এ mean > median এবং max অনেক বড় (যেমন Fresh-এর max 112,151 যেখানে median ~8,504) → তীব্র **right-skew**।

### Histogram ও Boxplot (`figures/spending_distributions.png`)
| Feature | Skewness (raw) |
|---|---|
| Fresh | 2.56 |
| Milk | 4.05 |
| Grocery | 3.59 |
| Frozen | 5.91 |
| Detergents_Paper | 3.63 |
| Delicassen | 11.15 |

সব feature-এ লম্বা ডান লেজ ও অনেক outlier (IQR rule অনুযায়ী প্রতিটিতে 20–43 টি; সবচেয়ে বেশি Frozen-এ)। অল্প কিছু বড় client বিশাল খরচ করে, বেশিরভাগ ছোট।

### Grocery বনাম Detergents_Paper scatter (`figures/grocery_vs_detergents.png`)
* দুটির মধ্যে খুব শক্তিশালী positive সম্পর্ক (**Pearson r ≈ 0.92**)।
* Channel অনুযায়ী রঙ করলে দেখা যায় Retail client-রা (Channel 2) উপরের-ডান দিকে — তারা মুদি ও ডিটারজেন্ট দুটোই বেশি কেনে; Horeca client-রা নিচে-বামে।
* Milk–Grocery (r ≈ 0.73) ও Milk–Detergents_Paper (r ≈ 0.66)-ও শক্তিশালী — এই তিনটি মিলে "retail basket" বোঝায়।
