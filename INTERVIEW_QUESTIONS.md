# Task 4: Interview Questions and Answers

Answers refer to the results of this project (Telco churn, logistic regression).

**1. How does logistic regression differ from linear regression?** Linear regression predicts a continuous value directly (`y = w·x + b`) and is fitted by least squares. Logistic regression passes that linear score through the sigmoid to output a probability between 0 and 1 for a class, and is fitted by maximum likelihood (log loss). It is a classification model despite the name.

**2. What is the sigmoid function?** `sigma(z) = 1 / (1 + e^-z)`. It squashes any real number into (0, 1): large positive z gives close to 1, large negative z gives close to 0, and z = 0 gives exactly 0.5. Here z = `w·x + b` is the log-odds of churn, so each coefficient shifts the log-odds linearly and `exp(coef)` is an odds ratio. See `02_sigmoid.png`.

**3. What is precision vs recall?** Precision = TP / (TP + FP): of the customers flagged as churners, how many really churn (65% at threshold 0.5). Recall = TP / (TP + FN): of all real churners, how many were caught (56% at 0.5, 74% at 0.32). Raising one usually lowers the other; F1 is their harmonic mean.

**4. What is the ROC-AUC curve?** The ROC curve plots true positive rate against false positive rate as the threshold sweeps from 0 to 1. AUC is the area under it: the probability that a random churner gets a higher score than a random non-churner (0.5 = random, 1 = perfect). Ours is 0.843. It is threshold-independent, so it measures ranking quality, not the final decisions.

**5. What is the confusion matrix?** A table of actual vs predicted classes with four counts: TP, TN, FP (false alarm) and FN (missed churner). All other classification metrics are computed from it (`03_confusion_matrices.png`).

**6. What happens if classes are imbalanced?** The model is pulled toward the majority class, accuracy becomes misleading (73.5% for a model that never predicts churn), and recall on the minority class suffers (55.6% at the default threshold). Remedies: stratified splitting, `class_weight="balanced"`, threshold tuning, resampling, and judging with precision, recall, F1, PR-AUC and ROC-AUC instead of accuracy. All of these except resampling are used here.

**7. How do you choose the threshold?** Not by default 0.5. Plot precision, recall and F1 against the threshold (`06_threshold_tuning.png`), pick based on the cost of a false positive vs a false negative (or maximise F1 if costs are equal), and choose it on training or validation data, never on the test set. Here it is 0.32.

**8. Can logistic regression be used for multi-class problems?** Yes. One-vs-Rest trains one binary classifier per class and picks the highest probability; multinomial (softmax) logistic regression models all classes jointly, which is scikit-learn's default for 3 or more classes.
