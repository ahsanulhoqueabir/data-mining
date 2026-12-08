# ০৪. Evaluation, তুলনা ও Conclusion (Task 7)

## Evaluation metric
* **Accuracy** — মোট সঠিক prediction-এর অনুপাত।
* **Precision** — যাদের "churn করবে" বলা হয়েছে তাদের মধ্যে কতজন আসলেই churn করেছে।
* **Recall** — যারা আসলে churn করেছে তাদের মধ্যে কতজনকে model ধরতে পেরেছে।
* **F1-Score** — Precision ও Recall-এর harmonic mean।
* **ROC-AUC** — সব threshold বিবেচনা করে churner ও non-churner আলাদা করার সামর্থ্য (1 = perfect, 0.5 = random)।

## Comparison table (Test set, 1,409 customer)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree (Baseline) | 0.7260 | 0.4838 | 0.4786 | 0.4812 | 0.6465 |
| Bagging Classifier | 0.7821 | 0.6084 | 0.5027 | 0.5505 | 0.8180 |
| Random Forest | 0.7850 | 0.6179 | 0.4973 | 0.5511 | 0.8253 |
| AdaBoost | 0.7892 | **0.6546** | 0.4358 | 0.5233 | 0.8408 |
| Gradient Boosting | 0.7984 | 0.6552 | 0.5080 | 0.5723 | 0.8422 |
| Soft Voting Ensemble | **0.7999** | 0.6513 | **0.5294** | **0.5841** | 0.8437 |
| Stacking Ensemble | 0.7991 | 0.6512 | 0.5241 | 0.5807 | **0.8448** |

* **ROC curve** (`figures/roc_curves.png`): সব model এক figure-এ। Decision Tree-এর curve প্রায় একটি সরল কোণ (AUC 0.646), কারণ unpruned tree প্রায় শুধু 0/1 probability দেয়। সব ensemble-এর curve কাছাকাছি (AUC 0.82–0.845); Voting ও Stacking সবচেয়ে উপরে।
* **Feature importance** (`figures/feature_importance.png`):
  * Gradient Boosting top 10: tenure, InternetService_Fiber optic, PaymentMethod_Electronic check, Contract_Two year, TotalCharges, Contract_One year, MonthlyCharges, PaperlessBilling_Yes, OnlineSecurity_Yes, TechSupport_Yes
  * Random Forest top 10: TotalCharges, tenure, MonthlyCharges, Electronic check, Fiber optic, Contract_Two year, OnlineSecurity_Yes, gender_Male, PaperlessBilling_Yes, TechSupport_Yes
  * Random Forest-এর impurity importance continuous feature-এর প্রতি biased (অনেক split point থাকে বলে) — তাই `gender_Male`-এর মতো দুর্বল feature-ও top 10-এ এসেছে। Gradient Boosting-এর ranking এখানে বেশি নির্ভরযোগ্য।

## Conclusion

1. **Baseline-এর তুলনায় ensemble:** প্রতিটি ensemble single Decision Tree-কে সব metric-এ হারিয়েছে। Accuracy 72.6% থেকে প্রায় 80% এবং ROC-AUC 0.646 থেকে 0.845-এ উঠেছে। সবচেয়ে ভালো হলো **Soft Voting** (accuracy 0.7999, F1 0.5841) ও **Stacking** (ROC-AUC 0.8448) — ভিন্ন ধরনের model একত্র করায় সবচেয়ে স্থিতিশীল ফল পাওয়া গেছে।
2. **Variance vs bias trade-off:**
   * Bagging/Random Forest-এ train accuracy 99.8% কিন্তু test ~78% — তারা single tree-এর variance কমিয়েছে (test accuracy +6%), তবে deep tree হওয়ায় কিছু overfitting রয়ে গেছে।
   * AdaBoost/Gradient Boosting shallow learner দিয়ে sequential-ভাবে bias কমিয়েছে; train-test gap মাত্র 0.01–0.03 এবং test accuracy (0.789–0.798) bagging-এর চেয়েও ভালো। AdaBoost-এর precision বেশি কিন্তু recall সবচেয়ে কম (0.436) — সে সতর্ক, কম customer-কে churner বলে।
3. **Churn-এর প্রধান তিনটি কারণ:** (i) **tenure** — নতুন customer-রা সবচেয়ে বেশি চলে যায়; (ii) **Contract type** — month-to-month contract-এ churn 42.7%, two-year-এ মাত্র 2.8%; (iii) **Fiber optic internet** — এই customer-দের churn 41.9%। এর পরেই আছে Electronic check payment ও উচ্চ MonthlyCharges।
4. **Retention team কীভাবে ব্যবহার করবে:** Stacking model-এর churn probability দিয়ে test customer-দের তিন ভাগে ভাগ করা হয়েছে:

   | Risk tier | Probability | Customer | প্রকৃত churn rate |
   |---|---|---|---|
   | High | > 0.6 | 214 | **72.4%** |
   | Medium | 0.3–0.6 | 266 | 41.4% |
   | Low | < 0.3 | 929 | 11.7% |

   অর্থাৎ মাত্র 15% customer (High tier)-এর মধ্যে প্রায় তিন-চতুর্থাংশই সত্যিই চলে যায়। Retention team সীমিত বাজেট সবার আগে এই High-risk গ্রুপে খরচ করতে পারে — যেমন month-to-month customer-দের ছাড়সহ one/two-year contract-এ upgrade-এর প্রস্তাব, fiber customer-দের loyalty discount বা free OnlineSecurity/TechSupport, এবং electronic check ব্যবহারকারীদের auto-pay-তে নেওয়া। Medium tier-এ কম খরচের পদক্ষেপ (email, survey) নেওয়া যায়। ব্যবসার লক্ষ্য অনুযায়ী (একজন churner হারানোর খরচ বনাম offer-এর খরচ) decision threshold 0.5 থেকে কমিয়ে recall বাড়ানো যায়।
