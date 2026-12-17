# Task 4: Classification with Logistic Regression
**Telco Customer Churn Prediction** | AI & ML Internship

**Objective:** build a binary classifier with logistic regression (will a customer churn: yes/no).
**Tools:** Scikit-learn, Pandas, Matplotlib.
**Dataset:** IBM Telco Customer Churn, 7,043 customers, 20 features, 26.5% churn (`Telco-Customer-Churn.csv`).

## What I did (follows the task's mini guide)
| Step in the task | What I did | Output |
|---|---|---|
| 1. Choose a binary classification dataset | Telco churn (churn = 1, stay = 0). Cleaned `TotalCharges`, dropped the ID column | `01_eda.png` |
| 2. Train/test split and standardize features | 80/20 stratified split; `StandardScaler` on numeric features inside a Pipeline (fitted on training data only) | |
| 3. Fit a Logistic Regression model | `LogisticRegression`, regularisation `C` chosen by 5-fold cross-validation | |
| 4. Evaluate with confusion matrix, precision, recall, ROC-AUC | All four, plus F1 and PR-AUC | `03_confusion_matrices.png`, `04_roc_curve.png`, `05_precision_recall_curve.png`, `model_comparison.csv` |
| 5. Tune threshold and explain the sigmoid | Threshold chosen on training data only (0.50 to 0.32); sigmoid plotted and explained below | `06_threshold_tuning.png`, `02_sigmoid.png` |

## Results (test set, 1,409 customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline: always predict "stay" | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression, threshold 0.50 | 0.803 | 0.652 | 0.556 | 0.600 | 0.843 |
| Logistic Regression, **tuned threshold 0.32** | 0.762 | 0.537 | 0.738 | **0.622** | 0.843 |

Cross-validated ROC-AUC: 0.845 +/- 0.013. (A third variant with `class_weight="balanced"` is in `model_comparison.csv`.)

![Confusion matrices](03_confusion_matrices.png)

## Key takeaways
- **Accuracy is misleading on imbalanced data:** a model that never predicts churn gets 73.5% accuracy and catches no churners, so precision, recall and ROC-AUC are used instead.
- **Threshold tuning:** lowering the threshold from 0.50 to 0.32 catches 68 more churners (recall 56% to 74%) at the cost of 127 more false alarms. The threshold was chosen from cross-validated predictions on the training set, so the test results are unbiased.
- **Multicollinearity:** `MonthlyCharges` is 99.9% explained by the other features (VIF about 865), which gave misleading coefficients, so it was dropped. This did not reduce accuracy (cross-validated AUC 0.8464 vs 0.8460).
- **Drivers of churn (odds ratios):** a two-year contract cuts churn odds by about 75% (odds ratio 0.25), longer tenure lowers them, fiber optic roughly doubles them (2.2), and tech support (0.69) and online security (0.65) reduce them. These are associations, not proof of cause (`07_odds_ratios.png`).

## The sigmoid function
Logistic regression first computes a linear score `z = w1*x1 + w2*x2 + ... + b`, then passes it through the sigmoid `sigma(z) = 1 / (1 + e^-z)`, which squashes any number into a probability between 0 and 1. z = 0 gives 0.5, large positive z gives close to 1 (likely churn) and large negative z gives close to 0. A customer is predicted to churn when `sigma(z)` is above the threshold. Here z is the log-odds of churn, so `exp(coefficient)` is an odds ratio. See `02_sigmoid.png`.

## Files
- `logistic_regression_churn.py`: full pipeline (run this)
- `Telco-Customer-Churn.csv`: dataset
- `INTERVIEW_QUESTIONS.md`: answers to all 8 interview questions
- `console_output.txt`: console output of the run
- `model_comparison.csv`, `metrics.json`, `coefficients_odds_ratios.csv`: numeric results
- `01_eda.png` to `07_odds_ratios.png`: plots

## How to run
```bash
pip install -r requirements.txt
python logistic_regression_churn.py
```
