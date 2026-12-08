# ০২. Data Preprocessing (Task 3)

## ধাপসমূহ
1. **X ও y আলাদা করা:** `X` = 13 টি feature, `y` = `target`।
2. **One-hot encoding:** `cp`, `restecg`, `slope`, `thal` — এগুলো সংখ্যায় লেখা হলেও আসলে **nominal category** (যেমন cp=3 মানে cp=1-এর "তিনগুণ" নয়)। তাই `pd.get_dummies()` দিয়ে প্রতিটি category-কে আলাদা 0/1 column বানানো হয়েছে। ফলাফল: **302 × 23** feature matrix। (`sex`, `fbs`, `exang` আগে থেকেই binary; `ca` ordinal count হিসেবে রাখা হয়েছে।)
3. **Train-test split:** `train_test_split(test_size=0.20, stratify=y, random_state=42)` → Train 241, Test 61। দুই সেটে class অনুপাত একই (train 131/110, test 33/28)।
4. **StandardScaler:** শুধু `X_train`-এ `fit_transform`, তারপর একই scaler দিয়ে `X_test`-এ শুধু `transform`। প্রতিটি feature-কে mean 0, standard deviation 1-এ আনা হয়।

## কেন StandardScaler শুধু training set-এ fit করতে হবে?
* Scaler fit করা মানে data থেকে **mean ও standard deviation শেখা**। যদি split-এর আগে পুরো dataset-এ fit করা হয়, তাহলে test set-এর তথ্য (এর mean/std) training প্রক্রিয়ায় ঢুকে যায় — একে বলে **data leakage**।
* Test set-এর কাজ হলো "ভবিষ্যতের অদেখা রোগী"-কে অনুকরণ করা। বাস্তবে নতুন রোগীর data আগে থেকে জানা যায় না, তাই preprocessing-এর সব parameter শুধু training data থেকেই আসতে হবে।
* Leakage হলে test score আশাবাদী (optimistic) হয় এবং বাস্তবে model খারাপ করে। ছোট dataset-এ (মাত্র 302 জন) এই প্রভাব আরও বেশি।
* একই কারণে GridSearchCV-তে আরও কঠোরভাবে করতে চাইলে scaler-কে `Pipeline`-এ রাখা যায়, যাতে প্রতিটি CV fold-এ আলাদা fit হয়।
