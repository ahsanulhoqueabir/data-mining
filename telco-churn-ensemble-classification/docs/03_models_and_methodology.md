# ০৩. Model ও Methodology (Task 4–6)

## Ensemble learning কী?

একাধিক model (base learner) একত্রে ব্যবহার করে একটি শক্তিশালী model বানানোই ensemble learning। মূল তিন ধরন:
* **Bagging** — একই ধরনের অনেক model আলাদা bootstrap sample-এ **parallel**-ভাবে train করে vote/average করা → মূলত **variance কমায়**।
* **Boosting** — দুর্বল model গুলো **sequential**-ভাবে train হয়, প্রতিটি আগেরটির ভুল ঠিক করার চেষ্টা করে → মূলত **bias কমায়**।
* **Voting/Stacking** — **ভিন্ন ধরনের** model-এর prediction একত্র করা (diversity কাজে লাগানো)।

## Task 4: Baseline Decision Tree ও Bagging

| Model | Hyperparameter |
|---|---|
| Decision Tree (Baseline) | `DecisionTreeClassifier(random_state=42)` — কোনো depth limit নেই |
| Bagging Classifier | `BaggingClassifier(n_estimators=100, random_state=42)` — base estimator ডিফল্টভাবে Decision Tree |
| Random Forest | `RandomForestClassifier(n_estimators=100, random_state=42)` |

**Train vs Test accuracy:**

| Model | Train | Test | Gap |
|---|---|---|---|
| Decision Tree | 0.9980 | 0.7260 | 0.2720 |
| Bagging | 0.9980 | 0.7821 | 0.2159 |
| Random Forest | 0.9980 | 0.7850 | 0.2131 |

### Bagging কীভাবে variance ও overfitting কমায়
* পূর্ণ গভীর একটি Decision Tree training data প্রায় মুখস্থ করে ফেলে (train 99.8%) কিন্তু test-এ মাত্র 72.6% — এটা **high variance / overfitting**-এর উদাহরণ। Data সামান্য বদলালেই tree অনেক বদলে যায়।
* **Bagging (Bootstrap Aggregating):** training set থেকে replacement সহ (bootstrap) 100 টি আলাদা sample নিয়ে 100 টি tree train করা হয়, তারপর তাদের vote/probability গড় করা হয়। প্রতিটি tree নিজে overfit করলেও তাদের ভুলগুলো পুরোপুরি এক নয়, তাই গড় করলে noise অনেকটা বাতিল হয়ে যায়। B টি model-এর প্রতিটির variance σ² ও পারস্পরিক correlation ρ হলে গড়ের variance = ρσ² + (1−ρ)σ²/B।
* **Random Forest** প্রতি split-এ শুধু কিছু random feature বিবেচনা করে, ফলে tree গুলোর correlation (ρ) আরও কমে → আরও ভালো variance reduction।
* ফলাফল: test accuracy 72.6% → 78.2–78.5%, ROC-AUC 0.65 → 0.82। তবে member গুলো unpruned tree হওয়ায় train accuracy এখনো ~99.8%।

## Task 5: Boosting

| Model | Hyperparameter | Train | Test |
|---|---|---|---|
| AdaBoost | `n_estimators=100, learning_rate=0.5` | 0.7993 | 0.7892 |
| Gradient Boosting | `n_estimators=100, learning_rate=0.1, max_depth=3` | 0.8252 | 0.7984 |

* **AdaBoost:** প্রতিটি নতুন weak learner (decision stump) তৈরির আগে ভুল-classify হওয়া sample-এর weight বাড়ানো হয়, যাতে পরের learner সেগুলোর উপর মনোযোগ দেয়। শেষে weighted vote।
* **Gradient Boosting:** প্রতিটি নতুন ছোট tree (depth 3) বর্তমান ensemble-এর residual, অর্থাৎ log-loss-এর negative gradient-এর উপর fit হয়। `learning_rate` প্রতিটি tree-এর অবদান ছোট রাখে।
* Shallow learner হওয়ায় train-test gap খুব ছোট (0.01–0.03) — overfitting প্রায় নেই।

### Bonus: XGBoost ও HistGradientBoosting

| Model | Train Acc | Test Acc | ROC-AUC | Training time* |
|---|---|---|---|---|
| Gradient Boosting (sklearn) | 0.8252 | 0.7984 | 0.8422 | ~0.56 s |
| XGBoost | 0.8209 | 0.7991 | 0.8451 | ~0.05 s |
| HistGradientBoosting | 0.8766 | 0.7885 | 0.8330 | ~0.25 s |

\*Training time মেশিনভেদে কিছুটা বদলায়। Accuracy প্রায় একই, কিন্তু XGBoost ও HistGradientBoosting দ্রুত — কারণ তারা **histogram-based split finding** (feature-কে সর্বোচ্চ 256 bin-এ ভাগ করে) ও multi-threading ব্যবহার করে, যেখানে classic Gradient Boosting প্রতিটি sorted value স্ক্যান করে। বড় dataset-এ এই পার্থক্য আরও বাড়ে।

## Task 6: Voting ও Stacking

দুটিতেই একই তিনটি ভিন্ন ধরনের base learner:
1. **Logistic Regression** — `StandardScaler` pipeline-এর ভেতরে (linear, scale-sensitive model)
2. **Random Forest** — bagging-এর deep tree
3. **Gradient Boosting** — boosting-এর shallow tree

* **Soft Voting** (`VotingClassifier(voting='soft')`): তিনটি model-এর churn probability-র গড় নেয়; গড় > 0.5 হলে churn।
* **Stacking** (`StackingClassifier`, `cv=5`, `stack_method='predict_proba'`): base model গুলোর 5-fold **out-of-fold** probability একটি Logistic Regression **meta-learner**-এর input হিসেবে যায়; meta-learner শেখে কোন model-কে কতটা বিশ্বাস করতে হবে। শেখা weight: LR 3.07, RF 0.32, GB 2.32 — অর্থাৎ এই dataset-এ Logistic Regression ও Gradient Boosting সবচেয়ে বেশি কাজে লেগেছে।
* দুটো ensemble-ই `X_train`-এ fit করে `X_test`-এর জন্য probability (`predict_proba`) বের করা হয়েছে।
