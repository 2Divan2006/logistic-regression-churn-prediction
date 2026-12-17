"""
Task 4 - Classification with Logistic Regression (AI & ML Internship)
Customer churn prediction (Telco): binary classification with logistic regression.

Covers: train/test split, standardisation, logistic regression, confusion matrix,
precision / recall / ROC-AUC, class imbalance, threshold tuning and the sigmoid.

Usage:  python logistic_regression_churn.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).parent          # flat layout: outputs are saved next to the script
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})


# ------------------------------------------------------------------ 1. data
def load_clean(path):
    df = pd.read_csv(path)
    log = {"raw_rows": len(df), "columns": df.shape[1]}
    df = df.drop(columns=["customerID"])               # identifier, not a feature

    # TotalCharges is text because 11 rows are blank - all are brand-new customers (tenure 0)
    tc = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    log["blank_totalcharges"] = int(tc.isna().sum())
    log["blank_rows_all_tenure_zero"] = bool((df.loc[tc.isna(), "tenure"] == 0).all())
    df["TotalCharges"] = tc.fillna(0)                  # no billing yet -> 0

    # "No internet/phone service" is the same as "No" for the add-on columns
    df = df.replace({"No internet service": "No", "No phone service": "No"})

    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    log["missing_after_cleaning"] = int(df.isna().sum().sum())
    log["churn_rate"] = round(float(df["Churn"].mean()), 4)
    return df, log


def metrics_row(name, y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"Model": name, "Threshold": round(float(thr), 2),
            "Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred),
            "ROC_AUC": roc_auc_score(y_true, prob),
            "PR_AUC": average_precision_score(y_true, prob),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


df, clean_log = load_clean(ROOT / "Telco-Customer-Churn.csv")
print("Cleaning:", clean_log)

X, y = df.drop(columns="Churn"), df["Churn"]

# Multicollinearity check: MonthlyCharges is almost exactly the sum of the plan/add-on
# services a customer has, so it is redundant and makes coefficients unstable/misleading.
_d = pd.get_dummies(X, drop_first=True, dtype=float)
_o = _d.drop(columns="MonthlyCharges")
mc_r2 = LinearRegression().fit(_o, _d["MonthlyCharges"]).score(_o, _d["MonthlyCharges"])
print(f"MonthlyCharges explained by the other features: R2 = {mc_r2:.4f} (VIF ~ {1 / (1 - mc_r2):.0f}) -> dropped")
X_full = X.copy()                        # kept only for the ablation check below
X = X.drop(columns="MonthlyCharges")
num_cols = ["tenure", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

# ---------------------------------------------------------------------- EDA
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
counts = y.map({0: "Stayed", 1: "Churned"}).value_counts()
ax[0].bar(counts.index, counts.values, color=["tab:blue", "tab:red"])
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 40, f"{v} ({v / len(y):.1%})", ha="center")
ax[0].set(title="Class distribution (imbalanced)", ylabel="customers")
rate = df.groupby("Contract")["Churn"].mean().sort_values()
ax[1].bar(rate.index, rate.values * 100, color="tab:orange")
for i, v in enumerate(rate.values):
    ax[1].text(i, v * 100 + 0.8, f"{v:.1%}", ha="center")
ax[1].set(title="Churn rate by contract type", ylabel="% churned")
ax[2].hist([df.loc[y == 0, "tenure"], df.loc[y == 1, "tenure"]], bins=24, stacked=True,
           label=["Stayed", "Churned"], color=["tab:blue", "tab:red"])
ax[2].set(title="Tenure: churn is concentrated in new customers", xlabel="tenure (months)")
ax[2].legend()
fig.tight_layout(); fig.savefig(ROOT / "01_eda.png"); plt.close(fig)

# ----------------------------------------------------- 2. split + standardise
# Stratified: keeps the ~26.5% churn rate identical in train and test.
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train {len(X_tr)} (churn {y_tr.mean():.3f}) | Test {len(X_te)} (churn {y_te.mean():.3f})")


def make_pipe(class_weight=None, C=1.0, nums=None, cats=None):
    # StandardScaler is fitted on the training folds only (inside the pipeline) -> no leakage
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums or num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cats or cat_cols),
    ])
    return Pipeline([("prep", pre),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight,
                                                max_iter=2000, random_state=SEED))])


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
grid = {"clf__C": np.logspace(-3, 2, 11)}

# ---------------------------------------------------------- 3. fit the models
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)

gs = GridSearchCV(make_pipe(), grid, scoring="roc_auc", cv=skf).fit(X_tr, y_tr)
lr = gs.best_estimator_
# Ablation: does dropping MonthlyCharges hurt predictive power? (same split, same grid)
_n = ["tenure", "MonthlyCharges", "TotalCharges"]
_c = [c for c in X_full.columns if c not in _n]
gs_full = GridSearchCV(make_pipe(nums=_n, cats=_c), grid, scoring="roc_auc", cv=skf).fit(X_full.loc[X_tr.index], y_tr)
ablation = {"cv_auc_with_MonthlyCharges": float(gs_full.best_score_),
            "cv_auc_without_MonthlyCharges": float(gs.best_score_),
            "test_auc_with_MonthlyCharges": float(roc_auc_score(y_te, gs_full.predict_proba(X_full.loc[X_te.index])[:, 1])),
            "test_auc_without_MonthlyCharges": float(roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1]))}
print("Ablation:", {k: round(v, 4) for k, v in ablation.items()})
gs_bal = GridSearchCV(make_pipe("balanced"), grid, scoring="roc_auc", cv=skf).fit(X_tr, y_tr)
lr_bal = gs_bal.best_estimator_
print(f"Best C (plain) = {gs.best_params_['clf__C']:.3g} | best C (balanced) = {gs_bal.best_params_['clf__C']:.3g}")

# -------------------------------------------------- 4/5. threshold tuning
# The threshold is chosen ONLY from out-of-fold predictions on the TRAINING set,
# so the test set stays untouched until the final evaluation.
oof = cross_val_predict(make_pipe(C=gs.best_params_["clf__C"]), X_tr, y_tr, cv=skf,
                        method="predict_proba")[:, 1]
thr_grid = np.arange(0.05, 0.96, 0.01)
f1s = np.array([f1_score(y_tr, (oof >= t).astype(int)) for t in thr_grid])
precs = np.array([precision_score(y_tr, (oof >= t).astype(int), zero_division=0) for t in thr_grid])
recs = np.array([recall_score(y_tr, (oof >= t).astype(int)) for t in thr_grid])
best_thr = float(thr_grid[f1s.argmax()])
print(f"F1-optimal threshold from CV on training data: {best_thr:.2f}")

p_base = base.predict_proba(X_te)[:, 1]
p_lr = lr.predict_proba(X_te)[:, 1]
p_bal = lr_bal.predict_proba(X_te)[:, 1]
rows = [metrics_row("A. Baseline: always predict 'stay'", y_te, p_base, 0.5),
        metrics_row("B. Logistic Regression (threshold 0.50)", y_te, p_lr, 0.5),
        metrics_row("C. Logistic Regression, class_weight=balanced (0.50)", y_te, p_bal, 0.5),
        metrics_row(f"D. Logistic Regression, tuned threshold ({best_thr:.2f})", y_te, p_lr, best_thr)]
res = pd.DataFrame(rows)
res.to_csv(ROOT / "model_comparison.csv", index=False)

cv_auc = cross_val_score(make_pipe(C=gs.best_params_["clf__C"]), X, y, cv=skf, scoring="roc_auc")

# ------------------------------------------------------------------- plots
# Sigmoid + the model's own predictions
z = lr.decision_function(X_te)
zz = np.linspace(-8, 8, 400)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].plot(zz, 1 / (1 + np.exp(-zz)), "k", lw=2.5)
ax[0].axhline(0.5, color="gray", ls="--"); ax[0].axvline(0, color="gray", ls="--")
ax[0].axhline(best_thr, color="tab:red", ls=":", label=f"tuned threshold = {best_thr:.2f}")
ax[0].set(title=r"Sigmoid function  $\sigma(z)=1/(1+e^{-z})$", xlabel="z = w·x + b (log-odds)",
          ylabel="P(churn)"); ax[0].legend()
bins = np.linspace(0, 1, 26)
ax[1].hist(p_lr[(y_te == 0).values], bins=bins, alpha=0.6, color="tab:blue", label="Actually stayed")
ax[1].hist(p_lr[(y_te == 1).values], bins=bins, alpha=0.6, color="tab:red", label="Actually churned")
ax[1].axvline(0.5, color="gray", ls="--", label="threshold 0.50")
ax[1].axvline(best_thr, color="k", ls=":", lw=2, label=f"tuned threshold {best_thr:.2f}")
ax[1].set(title="Sigmoid output (predicted P(churn)) on the test set, by true class",
          xlabel="predicted probability of churn", ylabel="customers"); ax[1].legend()
fig.tight_layout(); fig.savefig(ROOT / "02_sigmoid.png"); plt.close(fig)

# Confusion matrices
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for a, thr, title in [(ax[0], 0.5, "Threshold 0.50"), (ax[1], best_thr, f"Tuned threshold {best_thr:.2f}")]:
    cm = confusion_matrix(y_te, (p_lr >= thr).astype(int))
    a.imshow(cm, cmap="Blues"); a.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f"{v}\n({v / cm[i].sum():.0%} of row)", ha="center", va="center",
               color="white" if v > cm.max() / 2 else "black")
    a.set_xticks([0, 1]); a.set_xticklabels(["Pred: stay", "Pred: churn"])
    a.set_yticks([0, 1]); a.set_yticklabels(["Actual: stay", "Actual: churn"]); a.set_title(title)
fig.tight_layout(); fig.savefig(ROOT / "03_confusion_matrices.png"); plt.close(fig)

# ROC
fpr, tpr, _ = roc_curve(y_te, p_lr)
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(fpr, tpr, lw=2.5, label=f"Logistic Regression (AUC = {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.5)")
for thr, col in [(0.5, "tab:green"), (best_thr, "tab:red")]:
    pr = (p_lr >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pr).ravel()
    ax.scatter(fp / (fp + tn), tp / (tp + fn), s=90, color=col, zorder=5, label=f"threshold {thr:.2f}")
ax.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate (recall)")
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(ROOT / "04_roc_curve.png"); plt.close(fig)

# Precision-recall
pc, rc, _ = precision_recall_curve(y_te, p_lr)
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(rc, pc, lw=2.5, label=f"Logistic Regression (AP = {average_precision_score(y_te, p_lr):.3f})")
ax.axhline(y_te.mean(), color="k", ls="--", label=f"No-skill = churn rate ({y_te.mean():.3f})")
ax.set(title="Precision-Recall curve (test set)", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
ax.legend(); fig.tight_layout(); fig.savefig(ROOT / "05_precision_recall_curve.png"); plt.close(fig)

# Threshold tuning curve
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(thr_grid, precs, label="Precision"); ax.plot(thr_grid, recs, label="Recall")
ax.plot(thr_grid, f1s, label="F1", lw=2.5, color="k")
ax.axvline(best_thr, color="tab:red", ls="--", label=f"F1-optimal = {best_thr:.2f}")
ax.axvline(0.5, color="gray", ls=":", label="default 0.50")
ax.set(title="Threshold tuning (out-of-fold predictions on the training set)",
       xlabel="decision threshold", ylabel="score"); ax.legend()
fig.tight_layout(); fig.savefig(ROOT / "06_threshold_tuning.png"); plt.close(fig)

# Odds ratios
names = lr.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=[n.split("__", 1)[1] for n in names])
odds = pd.DataFrame({"coefficient": coef, "odds_ratio": np.exp(coef)})
odds = odds.reindex(odds["coefficient"].abs().sort_values(ascending=False).index)
odds.to_csv(ROOT / "coefficients_odds_ratios.csv")
top = odds.head(15).sort_values("odds_ratio")
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.barh(top.index, top["odds_ratio"] - 1, left=1,
        color=["tab:red" if v > 1 else "tab:blue" for v in top["odds_ratio"]])
ax.axvline(1, color="k"); ax.set_xscale("log")
ax.set(title="Top 15 drivers of churn: odds ratios\n(red raises churn odds, blue lowers; numeric features per 1 std dev)",
       xlabel="odds ratio (log scale)")
fig.tight_layout(); fig.savefig(ROOT / "07_odds_ratios.png"); plt.close(fig)

# ------------------------------------------------------------------ results
out = {"cleaning": clean_log,
       "split": {"train": len(X_tr), "test": len(X_te), "seed": SEED, "stratified": True},
       "monthlycharges_R2_from_other_features": float(mc_r2),
       "ablation_monthlycharges": ablation,
       "best_C_plain": float(gs.best_params_["clf__C"]),
       "best_C_balanced": float(gs_bal.best_params_["clf__C"]),
       "tuned_threshold": best_thr,
       "cv_roc_auc_mean_std": [float(cv_auc.mean()), float(cv_auc.std())],
       "models": rows}
(ROOT / "metrics.json").write_text(json.dumps(out, indent=2, default=float))

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\n=== TEST-SET RESULTS ===")
print(res.round(3).to_string(index=False))
print(f"\n5-fold CV ROC-AUC (whole data, pipeline refit per fold): {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
print("\nTop 12 odds ratios:\n", odds.head(12).round(3).to_string())
