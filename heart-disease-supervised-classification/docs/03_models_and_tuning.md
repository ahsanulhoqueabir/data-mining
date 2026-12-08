# ০৩. Model Training ও Hyperparameter Tuning (Task 4–5)

## Task 4: Baseline model

| Model | Setting | মূল ধারণা |
|---|---|---|
| Logistic Regression | `max_iter=1000` | Feature-এর weighted sum-কে sigmoid দিয়ে probability-তে রূপান্তর করে; linear decision boundary। |
| K-Nearest Neighbors | `n_neighbors=5` | নতুন রোগীর সবচেয়ে কাছের 5 জন training রোগীর majority class নেয়; distance-based, তাই scaling জরুরি। |
| Random Forest | `n_estimators=100, random_state=42` | 100 টি decision tree-এর bootstrap + random feature subset ensemble; non-linear সম্পর্ক ধরতে পারে। |

তিনটি model-ই scaled `X_train`-এ train করে `X_test`-এর prediction বের করা হয়েছে।

## Task 5: GridSearchCV (5-fold cross-validation)
উভয় model-ই tune করা হয়েছে। CV split: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, scoring = accuracy।

### Random Forest
| Hyperparameter | মান |
|---|---|
| `n_estimators` | 50, 100, 200, 300 |
| `max_depth` | None, 3, 5, 7, 10 |
| `min_samples_leaf` | 1, 2, 4 |

মোট 60 টি combination × 5 fold। **Best:** `n_estimators=200, max_depth=5, min_samples_leaf=1` → **CV accuracy 0.8588**। `max_depth=5` দিয়ে tree-কে সীমিত রাখায় ছোট dataset-এ overfitting কমে।

### KNN
| Hyperparameter | মান |
|---|---|
| `n_neighbors` | 1, 3, 5, …, 31 |
| `metric` | euclidean, manhattan, minkowski |
| `weights` | uniform, distance |

**Best:** `n_neighbors=9, metric='manhattan', weights='uniform'` → **CV accuracy 0.8338**। `figures/knn_cv_curve.png`-এ k বনাম CV accuracy দেখানো হয়েছে — খুব ছোট k (1–3) noisy, k ≈ 9 এর কাছে সর্বোচ্চ।
