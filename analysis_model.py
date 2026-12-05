"""
TrendTrace - The Internet Trend Intelligence Platform
=====================================================
analysis_model.py

Machine Learning model for predicting Engagement_Level
(Low / Medium / High) and computing TrendScore for all
hashtags, platforms, and regions.

Models trained:
  1. Random Forest Classifier  (primary)
  2. Logistic Regression        (baseline)
  3. Gradient Boosting          (ensemble)

Usage:
    python analysis_model.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.metrics         import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_FILE   = os.path.join(BASE_DIR, "Cleaned_Viral_Social_Media_Trends.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
REPORT_FILE = os.path.join(OUTPUT_DIR, "model_report.txt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE    = 0.20
FIG_DPI      = 150

report_lines = []


def log(msg: str) -> None:
    print(msg)
    report_lines.append(msg)


def save_fig(filename: str) -> None:
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    log(f"  [saved] {filename}")


# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
log("=" * 60)
log("TrendTrace — ML Model Report")
log("=" * 60)

df = pd.read_csv(DATA_FILE, parse_dates=["Post_Date"])
log(f"\n[1] Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
log("\n[2] Feature Engineering")

df["Year"]       = df["Post_Date"].dt.year
df["Month"]      = df["Post_Date"].dt.month
df["DayOfWeek"]  = df["Post_Date"].dt.dayofweek   # 0=Mon ... 6=Sun
df["Quarter"]    = df["Post_Date"].dt.quarter

# Engagement rate — avoids division by zero
df["Engagement_Rate"] = np.where(
    df["Views"] > 0,
    (df["Likes"] + df["Shares"] + df["Comments"]) / df["Views"],
    0.0
)

# Virality score per post
df["Virality"] = df["Shares"] / (df["Views"] + 1)

log("  New features: Year, Month, DayOfWeek, Quarter, Engagement_Rate, Virality")

# ─────────────────────────────────────────────
# 3. ENCODE CATEGORICAL FEATURES
# ─────────────────────────────────────────────
log("\n[3] Encoding Categorical Features")

cat_cols = ["Platform", "Hashtag", "Content_Type", "Region"]
le_dict  = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    le_dict[col] = le
    log(f"  Encoded: {col} -> {col}_enc  ({df[col].nunique()} classes)")

# ─────────────────────────────────────────────
# 4. PREPARE FEATURES & TARGET
# ─────────────────────────────────────────────
log("\n[4] Preparing Feature Matrix")

FEATURE_COLS = [
    "Platform_enc", "Hashtag_enc", "Content_Type_enc", "Region_enc",
    "Views", "Likes", "Shares", "Comments",
    "Month", "DayOfWeek", "Quarter",
    "Engagement_Rate", "Virality"
]

TARGET_COL = "Engagement_Level"

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

# Encode target
le_target = LabelEncoder()
y_enc     = le_target.fit_transform(y)   # Low=0, Medium=1 or as fitted
log(f"  Target classes: {list(le_target.classes_)}")
log(f"  Feature count : {len(FEATURE_COLS)}")

# Scale features (required for Logistic Regression)
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_enc
)
log(f"\n  Train samples : {len(X_train)}")
log(f"  Test  samples : {len(X_test)}")

# ─────────────────────────────────────────────
# 5. TRAIN MODELS
# ─────────────────────────────────────────────
log("\n[5] Training Models")

models = {
    "Random Forest":       RandomForestClassifier(n_estimators=200,
                                                   max_depth=10,
                                                   random_state=RANDOM_STATE,
                                                   n_jobs=-1),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, solver="lbfgs"),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150,
                                                       learning_rate=0.1,
                                                       max_depth=5,
                                                       random_state=RANDOM_STATE)
}

results = {}

for name, model in models.items():
    log(f"\n  Training: {name}")
    model.fit(X_train, y_train)
    y_pred    = model.predict(X_test)
    acc       = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_scaled, y_enc, cv=5, scoring="accuracy")
    results[name] = {
        "model":    model,
        "y_pred":   y_pred,
        "accuracy": acc,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std()
    }
    log(f"    Test Accuracy     : {acc:.4f} ({acc*100:.2f}%)")
    log(f"    5-Fold CV Mean    : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ─────────────────────────────────────────────
# 6. MODEL COMPARISON CHART
# ─────────────────────────────────────────────
log("\n[6] Generating Model Comparison Chart")

model_names = list(results.keys())
accuracies  = [results[n]["accuracy"] for n in model_names]
cv_means    = [results[n]["cv_mean"]  for n in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, [a * 100 for a in accuracies],
               width, label="Test Accuracy (%)", color="#3498db", edgecolor="white")
bars2 = ax.bar(x + width/2, [c * 100 for c in cv_means],
               width, label="5-Fold CV Mean (%)", color="#2ecc71", edgecolor="white")

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Accuracy (%)", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(0, 115)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("14_model_comparison.png")

# ─────────────────────────────────────────────
# 7. BEST MODEL — DETAILED EVALUATION
# ─────────────────────────────────────────────
best_name  = max(results, key=lambda n: results[n]["accuracy"])
best_res   = results[best_name]
best_model = best_res["model"]
y_pred_best = best_res["y_pred"]

log(f"\n[7] Best Model: {best_name}  (Accuracy: {best_res['accuracy']*100:.2f}%)")
log("\n  Classification Report:")
cr = classification_report(y_test, y_pred_best,
                            target_names=le_target.classes_)
log(cr)

# ─────────────────────────────────────────────
# PLOT — Confusion Matrix
# ─────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=le_target.classes_)
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}",
             fontsize=13, fontweight="bold", pad=12)
save_fig("15_confusion_matrix.png")

# ─────────────────────────────────────────────
# PLOT — Feature Importance (Random Forest)
# ─────────────────────────────────────────────
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    # Fallback: use Random Forest
    rf_model  = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_

feat_df = pd.DataFrame({
    "Feature":    FEATURE_COLS,
    "Importance": importances
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 7))
colors = sns.color_palette("viridis", len(feat_df))
ax.barh(feat_df["Feature"], feat_df["Importance"],
        color=colors, edgecolor="white")
ax.set_title("Feature Importance", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score", fontsize=11)
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("16_feature_importance.png")

# ─────────────────────────────────────────────
# 8. TREND SCORING ENGINE
# ─────────────────────────────────────────────
log("\n[8] TrendScore Computation")

def minmax_norm(series: pd.Series) -> pd.Series:
    rng = series.max() - series.min()
    return (series - series.min()) / rng if rng > 0 else pd.Series(0.0, index=series.index)

# Most recent date in dataset for recency decay
max_date = df["Post_Date"].max()
df["Days_Since"]    = (max_date - df["Post_Date"]).dt.days
df["Recency_Score"] = 1 / (1 + df["Days_Since"] / 30)   # decay over 30-day window

# Aggregate by hashtag
ht_agg = df.groupby("Hashtag").agg(
    avg_views      = ("Views",         "mean"),
    avg_shares     = ("Shares",        "mean"),
    avg_likes      = ("Likes",         "mean"),
    avg_recency    = ("Recency_Score", "mean"),
    post_count     = ("Post_ID",       "count"),
    high_eng_count = ("Engagement_Level", lambda s: (s == "High").sum())
).reset_index()

ht_agg["high_eng_rate"] = ht_agg["high_eng_count"] / ht_agg["post_count"]

ht_agg["n_views"]   = minmax_norm(ht_agg["avg_views"])
ht_agg["n_shares"]  = minmax_norm(ht_agg["avg_shares"])
ht_agg["n_likes"]   = minmax_norm(ht_agg["avg_likes"])
ht_agg["n_recency"] = minmax_norm(ht_agg["avg_recency"])

ht_agg["TrendScore"] = (
    0.40 * ht_agg["n_views"]  +
    0.30 * ht_agg["n_shares"] +
    0.20 * ht_agg["n_likes"]  +
    0.10 * ht_agg["n_recency"]
)

ht_agg = ht_agg.sort_values("TrendScore", ascending=False).reset_index(drop=True)
ht_agg["Rank"] = ht_agg.index + 1

log("\n  Hashtag TrendScore Rankings:")
for _, row in ht_agg.iterrows():
    log(f"  #{int(row['Rank'])}  {row['Hashtag']:<15}  "
        f"TrendScore={row['TrendScore']:.4f}  "
        f"High%={row['high_eng_rate']*100:.1f}%  "
        f"Posts={int(row['post_count'])}")

# Platform TrendScore
pt_agg = df.groupby("Platform").agg(
    avg_views   = ("Views",  "mean"),
    avg_shares  = ("Shares", "mean"),
    avg_likes   = ("Likes",  "mean")
).reset_index()
pt_agg["n_views"]  = minmax_norm(pt_agg["avg_views"])
pt_agg["n_shares"] = minmax_norm(pt_agg["avg_shares"])
pt_agg["n_likes"]  = minmax_norm(pt_agg["avg_likes"])
pt_agg["TrendScore"] = (0.5 * pt_agg["n_views"] +
                         0.3 * pt_agg["n_shares"] +
                         0.2 * pt_agg["n_likes"])
pt_agg = pt_agg.sort_values("TrendScore", ascending=False)

log("\n  Platform TrendScore Rankings:")
for _, row in pt_agg.iterrows():
    log(f"    {row['Platform']:<12}  TrendScore={row['TrendScore']:.4f}")

# Region TrendScore
rg_agg = df.groupby("Region").agg(
    avg_views   = ("Views",  "mean"),
    avg_shares  = ("Shares", "mean"),
    avg_likes   = ("Likes",  "mean")
).reset_index()
rg_agg["n_views"]  = minmax_norm(rg_agg["avg_views"])
rg_agg["n_shares"] = minmax_norm(rg_agg["avg_shares"])
rg_agg["n_likes"]  = minmax_norm(rg_agg["avg_likes"])
rg_agg["TrendScore"] = (0.5 * rg_agg["n_views"] +
                          0.3 * rg_agg["n_shares"] +
                          0.2 * rg_agg["n_likes"])
rg_agg = rg_agg.sort_values("TrendScore", ascending=False)

log("\n  Region TrendScore Rankings:")
for _, row in rg_agg.iterrows():
    log(f"    {row['Region']:<12}  TrendScore={row['TrendScore']:.4f}")

# ─────────────────────────────────────────────
# PLOT — TrendScore Bar Chart (Hashtags)
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(ht_agg["Hashtag"], ht_agg["TrendScore"],
               color=sns.color_palette("rocket", len(ht_agg)),
               edgecolor="white")
for bar, val in zip(bars, ht_agg["TrendScore"]):
    ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=10)
ax.set_title("Hashtag TrendScore Ranking (TrendTrace Engine)",
             fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("TrendScore (0 to 1)", fontsize=11)
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
save_fig("17_trendscore_ranking.png")

# ─────────────────────────────────────────────
# SAVE TREND SCORES CSV
# ─────────────────────────────────────────────
trend_scores_path = os.path.join(OUTPUT_DIR, "trend_scores.csv")
save_cols = ["Rank", "Hashtag", "TrendScore", "avg_views",
             "avg_shares", "avg_likes", "high_eng_rate", "post_count"]
ht_agg[save_cols].to_csv(trend_scores_path, index=False)
log(f"\n  TrendScore table saved to: outputs/trend_scores.csv")

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
log("\n" + "=" * 60)
log("FINAL SUMMARY")
log("=" * 60)
log(f"  Best Model          : {best_name}")
log(f"  Best Accuracy       : {best_res['accuracy']*100:.2f}%")
log(f"  Top Trending Hashtag: {ht_agg.iloc[0]['Hashtag']}  "
    f"(TrendScore={ht_agg.iloc[0]['TrendScore']:.4f})")
log(f"  Top Platform        : {pt_agg.iloc[0]['Platform']}  "
    f"(TrendScore={pt_agg.iloc[0]['TrendScore']:.4f})")
log(f"  Top Region          : {rg_agg.iloc[0]['Region']}  "
    f"(TrendScore={rg_agg.iloc[0]['TrendScore']:.4f})")
log(f"\nAll outputs saved to: outputs/")
log("=" * 60)

# ─────────────────────────────────────────────
# WRITE MODEL REPORT
# ─────────────────────────────────────────────
with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nModel report saved to: {REPORT_FILE}")
print("TrendTrace Model Analysis Complete.")