# ০২. Data Preprocessing (Task 3)

## ধাপসমূহ

1. **`customerID` drop:** এটা প্রতিটি customer-এর unique identifier; এর কোনো predictive value নেই। রাখলে model এটা মুখস্থ করে overfit করতে পারত।
2. **`TotalCharges` → numeric:** `pd.to_numeric(..., errors='coerce')` দিয়ে convert করা হয়েছে; space string গুলো NaN হয়ে যায় (11 টি)।
3. **Missing value impute:** এই 11 জনের সবার `tenure = 0` — তারা এই মাসে যোগ দিয়েছে, তাই এখন পর্যন্ত মোট charge আসলেই **0**। এজন্য row drop না করে **0 দিয়ে impute** করা হয়েছে। এতে সব 7,043 customer থেকে যায় এবং কোনো কৃত্রিম তথ্য যোগ হয় না।
4. **Target encoding:** `Churn`: No → 0, Yes → 1।
5. **One-hot encoding:** 15 টি categorical predictor-এ `pd.get_dummies(..., drop_first=True)` প্রয়োগ করা হয়েছে। `drop_first=True` প্রতিটি category group থেকে একটি column বাদ দেয় (redundant/dummy-variable trap এড়াতে)। Encoding-এর পর feature matrix: **7,043 × 30**।
6. **Train-test split:** `train_test_split(test_size=0.20, stratify=y, random_state=42)` →
   * Train: 5,634 rows, Test: 1,409 rows
   * `stratify=y` থাকায় দুই সেটেই churn rate একই (26.54%)।

## কেন tree-based ensemble-এ feature scaling লাগে না, কিন্তু কিছু base learner-এ লাগে?

* **Tree-based model** (Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost) প্রতি split-এ একটি feature-এর উপর threshold rule ব্যবহার করে, যেমন `tenure <= 17.5`। Scaling (standardization বা min-max) মানগুলোর **ক্রম (order)** বদলায় না, শুধু threshold-এর সংখ্যাটা সরে যায়। ফলে একই split, একই impurity reduction এবং একই prediction পাওয়া যায় — scale এখানে অপ্রাসঙ্গিক।
* **Distance-based learner** (KNN, RBF-kernel SVM) Euclidean distance হিসাব করে। যে feature-এর range বড় (যেমন `TotalCharges` ~8,700 পর্যন্ত), সেটি 0/1 dummy feature-গুলোকে পুরোপুরি ঢেকে দেয়।
* **Gradient-based / regularized linear learner** (Logistic Regression, Neural Network) gradient descent দিয়ে weight শেখে এবং L2 penalty ব্যবহার করে। Unscaled feature হলে loss surface ill-conditioned হয় (ধীর বা অস্থির convergence) এবং penalty বিভিন্ন scale-এর coefficient-কে অসমভাবে শাস্তি দেয়।
* **Voting/Stacking ensemble-এ** প্রতিটি base learner নিজের প্রয়োজন নিজেই বহন করে। তাই Logistic Regression-কে `make_pipeline(StandardScaler(), LogisticRegression())`-এর ভেতরে রাখা হয়েছে — scaler শুধু training fold-এ fit হয় (data leakage হয় না), আর tree-member গুলো raw feature পায়।
