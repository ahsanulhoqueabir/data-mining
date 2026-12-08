# ০৪. Evaluation, Feature Importance ও Conclusion (Task 6–7)

## Task 6: Comparison table (test set, 61 জন রোগী)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.8197** | 0.8056 | **0.8788** | **0.8406** | **0.8972** |
| K-Nearest Neighbors | 0.7869 | 0.7778 | 0.8485 | 0.8116 | 0.8220 |
| Random Forest (Baseline) | 0.7541 | 0.7500 | 0.8182 | 0.7826 | 0.8777 |
| Tuned Random Forest | 0.8033 | 0.7838 | 0.8788 | 0.8286 | 0.8831 |
| Tuned KNN | **0.8197** | **0.8235** | 0.8485 | 0.8358 | 0.8804 |

**Best model নির্বাচনের নিয়ম:** সর্বোচ্চ F1-Score (সমান হলে ROC-AUC)। F1 ভালো কারণ এটা Precision ও Recall দুটোই বিবেচনা করে। এই নিয়মে **Logistic Regression** সেরা — এর recall (0.879) ও ROC-AUC (0.897) দুটোই সবচেয়ে বেশি।

**Confusion matrix (Logistic Regression):** 33 জন রোগীর মধ্যে 29 জন সঠিকভাবে ধরা পড়েছে (**4 টি false negative**); 28 জন সুস্থের মধ্যে 21 জন সঠিক (7 টি false positive)। ROC curve AUC = 0.897 (`figures/best_model_cm_roc.png`)।

### কেন medical diagnosis-এ Recall (Sensitivity) বেশি গুরুত্বপূর্ণ?
* **Recall = TP / (TP + FN)** — যাদের আসলে রোগ আছে তাদের কত শতাংশ ধরা পড়ল।
* **False negative** (রোগী কিন্তু model বলল সুস্থ) হলে রোগী চিকিৎসা পায় না → heart attack বা মৃত্যুর ঝুঁকি। **False positive** (সুস্থ কিন্তু model বলল রোগী) হলে বড়জোর অতিরিক্ত পরীক্ষা (ECG, stress test) লাগে — খরচ ও দুশ্চিন্তা, কিন্তু প্রাণঘাতী নয়।
* তাই দুই ধরনের ভুলের মূল্য অসমান। Accuracy দুই ভুলকে সমান গোনে এবং imbalanced data-তে বিভ্রান্ত করতে পারে (যেমন 10% রোগীর population-এ সবাইকে "সুস্থ" বললেই 90% accuracy, কিন্তু recall 0)।
* Screening tool-এর লক্ষ্য হলো রোগী মিস না করা; প্রয়োজনে decision threshold কমিয়ে recall আরও বাড়ানো যায় (precision কিছুটা কমার বিনিময়ে)।

### Feature scaling-এর প্রভাব (অতিরিক্ত পরীক্ষা)
| Model | Unscaled accuracy | Scaled accuracy |
|---|---|---|
| Logistic Regression | 0.8361 | 0.8197 |
| KNN | 0.6230 | **0.7869** |
| Random Forest | 0.7213 | 0.7541 |

KNN-এর জন্য scaling অপরিহার্য (+16 percentage point) কারণ unscaled অবস্থায় `chol` (100–560) ও `thalach`-এর মতো বড় range-এর feature distance-কে নিয়ন্ত্রণ করে। Random Forest তাত্ত্বিকভাবে scale-invariant; এখানকার পার্থক্য এসেছে tree-এর randomness ও খুব ছোট test set থেকে (61 জনে 1 জন = 1.6%)। Logistic Regression-এর পার্থক্যও এক রোগীর সমান, অর্থাৎ নগণ্য।

## Task 7: Feature Importance (`figures/feature_importance.png`)

| Rank | Random Forest feature | Importance | Logistic Regression feature | Coefficient |
|---|---|---|---|---|
| 1 | cp_0 | 0.1256 | ca | −0.815 |
| 2 | thalach | 0.1106 | sex | −0.769 |
| 3 | ca | 0.0941 | thalach | +0.699 |
| 4 | thal_2 | 0.0798 | cp_0 | −0.553 |
| 5 | oldpeak | 0.0790 | cp_2 | +0.443 |
| 6 | age | 0.0779 | exang | −0.424 |
| 7 | chol | 0.0763 | thal_3 | −0.347 |
| 8 | trestbps | 0.0693 | oldpeak | −0.340 |
| 9 | thal_3 | 0.0609 | trestbps | −0.317 |
| 10 | exang | 0.0501 | cp_3 | +0.315 |

### প্রধান তিনটি clinical indicator
দুই model-ই যে তিনটিকে সবচেয়ে উপরে রেখেছে:
1. **Chest pain type (`cp`)** — angina-জাতীয় বুকে ব্যথা হৃদপিণ্ডে রক্তপ্রবাহ কমে যাওয়ার (myocardial ischemia) প্রধান লক্ষণ। এই data-তে `cp = 0` থাকলে heart disease-এর সম্ভাবনা কম, আর `cp = 1–3` থাকলে বেশি।
2. **Maximum heart rate achieved (`thalach`)** — exercise-এর সময় হৃদপিণ্ড কতটা পরিশ্রম নিতে পারে তার মাপ। এটা cardiac fitness ও chronotropic response নির্দেশ করে; এই data-তে বেশি `thalach` → target=1।
3. **Number of major vessels (`ca`)** — fluoroscopy-তে দেখা যাওয়া প্রধান coronary vessel-এর সংখ্যা, যা coronary artery-র অবস্থা নির্দেশ করে। এই data-তে বেশি `ca` → target=1 কম।

এরপর আসে `thal` (thalassemia/perfusion defect), `oldpeak` (ST depression — ischemia-র ECG চিহ্ন) ও `exang`। লক্ষণীয়, `chol` ও `fbs`-এর প্রভাব খুবই কম।

## Conclusion
1. **Model তুলনা:** De-duplicated data-তে সহজ **Logistic Regression** সবচেয়ে ভালো করেছে (accuracy 0.820, recall 0.879, F1 0.841, ROC-AUC 0.897)। Baseline KNN (0.787) ও Random Forest (0.754) পিছিয়ে ছিল। ছোট, প্রায় linearly separable dataset-এ জটিল model-এর তেমন সুবিধা নেই।
2. **Scaling ও tuning-এর প্রভাব:** Scaling KNN-এর জন্য অপরিহার্য (accuracy 0.623 → 0.787)। Tuning-এ Random Forest-এর accuracy 0.754 → 0.803 এবং KNN-এর 0.787 → 0.820 হয়েছে; Tuned KNN Logistic Regression-এর accuracy-র সমান এবং precision-এ সেরা। তবে test set মাত্র 61 জন, তাই 1–2 জন রোগীর পার্থক্যেই ranking বদলাতে পারে।
3. **প্রভাবশালী feature:** chest pain type (`cp`), maximum heart rate (`thalach`), major vessel সংখ্যা (`ca`), এরপর `thal`, `oldpeak`, `exang`।
4. **Clinical ব্যবহার ও সীমাবদ্ধতা:** এমন risk-scoring model প্রাথমিক screening-এ ডাক্তারকে সাহায্য করতে পারে — রুটিন পরীক্ষার data থেকে উচ্চ-ঝুঁকির রোগী আগে চিহ্নিত করে আরও পরীক্ষার জন্য পাঠানো। কিন্তু সীমাবদ্ধতা আছে:
   * সেরা model-ও 33 জন রোগীর মধ্যে 4 জনকে মিস করেছে (**false negative**) — তাই model শুধু সহায়ক, চূড়ান্ত সিদ্ধান্ত ডাক্তারের।
   * Dataset খুব ছোট (302 জন unique রোগী) এবং কয়েকটি পুরোনো হাসপাতাল থেকে নেওয়া — অন্য population-এ generalize নাও করতে পারে।
   * Kaggle version-এ ব্যাপক duplicate ও কিছু অস্বাভাবিক label-coding আছে; বাস্তবে ব্যবহারের আগে বড়, পরিষ্কার ও externally validated data দরকার।
