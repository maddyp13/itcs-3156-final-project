"""
Movie Audience Rating Classification - Full ML Pipeline
========================================================
Predicting whether a movie receives a Bad / Mid / Good audience rating
using Random Forest and Gradient Boosting classifiers.

Contents:
  - 12,000 sample synthetic TMDB-inspired dataset
  - 15 engineered features
  - Random Forest: n_estimators=100, max_depth=12, min_samples_leaf=5
  - Gradient Boosting: n_estimators=100, max_depth=4, learning_rate=0.1
  - 5-fold stratified cross-validation (manual loop)
  - 8 figures: EDA + Results
  - metrics.json output
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
import json, os, warnings
warnings.filterwarnings('ignore')

# Output Directories
FIGS = 'figs/'
os.makedirs(FIGS, exist_ok=True)

# Color Palette
COLORS    = {'Bad': '#e74c3c', 'Mid': '#f39c12', 'Good': '#27ae60'}
CAT_ORDER = ['Bad', 'Mid', 'Good']

# STEP 1 — GENERATE DATASET
# Synthetic dataset inspired by The Movie Database (TMDB).
# 12,000 movies with realistic feature distributions and
# genre-level quality signals baked into vote_average.

print("=" * 60)
print("STEP 1: Generating dataset")
print("=" * 60)

np.random.seed(42)
N = 12000

genres    = ['Action','Comedy','Drama','Horror','Thriller',
             'Romance','Sci-Fi','Animation','Documentary','Adventure']
languages = ['en','fr','es','de','ja','ko','hi','it','pt','zh']

# Genre quality signal (Drama/Documentary tend to rate higher)
genre_quality = {
    'Drama': 0.4, 'Documentary': 0.5, 'Animation': 0.3, 'Romance': 0.1,
    'Action': -0.1, 'Comedy': 0.1, 'Horror': -0.2, 'Thriller': 0.0,
    'Sci-Fi': 0.1, 'Adventure': 0.0
}

runtime      = np.clip(np.random.normal(107, 22, N).astype(int), 60, 240)
release_year = np.random.randint(1990, 2024, N)
release_month= np.random.randint(1, 13, N)
genre_arr    = np.random.choice(genres, N,
                p=[0.18,0.15,0.20,0.08,0.10,0.07,0.08,0.06,0.04,0.04])
lang_arr     = np.random.choice(languages, N,
                p=[0.65,0.06,0.06,0.05,0.04,0.04,0.04,0.02,0.02,0.02])
budget       = np.clip(np.random.lognormal(17, 2.2, N).astype(int), 0, 400_000_000)
num_genres   = np.random.randint(1, 5, N)
num_companies= np.random.randint(1, 8, N)
cast_size    = np.random.randint(1, 50, N)

# Vote average with real feature influence + noise
vote_avg = np.array([
    np.clip(
        5.5
        + genre_quality.get(genre_arr[i], 0)
        + 0.3 * (lang_arr[i] == 'en')
        + 0.04 * (np.log1p(budget[i]) - 16)
        + 0.003 * (release_year[i] - 2005)
        - 0.002 * (runtime[i] - 107)
        + 0.1 * num_genres[i]
        + np.random.normal(0, 1.3),
        1, 10
    )
    for i in range(N)
])

revenue_noise = np.random.lognormal(0, 1.2, N)
revenue = np.clip(
    (budget * revenue_noise * (1 + 0.3 * (vote_avg - 5.5))).astype(int),
    0, 1_000_000_000
)
popularity  = np.clip(np.random.lognormal(1.5, 1.2, N), 0.1, 300)
vote_count  = np.clip(
    (np.random.lognormal(5, 1.8, N) * (1 + 0.1 * (vote_avg - 5.5))).astype(int),
    10, 20000
)

# Target: 3-class rating category
def categorize(v):
    if v < 5.0:  return 'Bad'
    if v < 7.0:  return 'Mid'
    return 'Good'

rating_category = [categorize(v) for v in vote_avg]

df = pd.DataFrame({
    'budget': budget, 'revenue': revenue, 'runtime': runtime,
    'popularity': popularity, 'vote_count': vote_count,
    'vote_average': vote_avg,
    'release_year': release_year, 'release_month': release_month,
    'genre': genre_arr, 'original_language': lang_arr,
    'num_genres': num_genres, 'num_companies': num_companies,
    'cast_size': cast_size, 'rating_category': rating_category
})

df.to_csv('movies.csv', index=False)
print(f"Dataset shape : {df.shape}")
print(f"Class counts  :\n{df['rating_category'].value_counts()[CAT_ORDER]}\n")

# STEP 2 — EXPLORATORY DATA ANALYSIS (5 figures)

print("=" * 60)
print("STEP 2: Exploratory Data Analysis")
print("=" * 60)

# Figure 1 — Class Distribution
fig, ax = plt.subplots(figsize=(7, 4))
counts = df['rating_category'].value_counts()[CAT_ORDER]
bars = ax.bar(CAT_ORDER, counts,
              color=[COLORS[c] for c in CAT_ORDER], width=0.5, edgecolor='white')
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
            f'{cnt:,}\n({cnt / len(df) * 100:.1f}%)',
            ha='center', va='bottom', fontsize=10)
ax.set_title('Distribution of Movie Rating Categories', fontsize=14, fontweight='bold')
ax.set_xlabel('Rating Category')
ax.set_ylabel('Number of Movies')
ax.set_ylim(0, counts.max() * 1.22)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(FIGS + 'fig1_class_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 1 saved — class distribution")

# Figure 2 — Vote Average Histogram
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df['vote_average'], bins=50, color='#3498db', alpha=0.85, edgecolor='white')
ax.axvline(5.0, color='#e74c3c', linestyle='--', lw=2, label='Bad/Mid threshold (5.0)')
ax.axvline(7.0, color='#27ae60', linestyle='--', lw=2, label='Mid/Good threshold (7.0)')
ax.set_title('Distribution of Vote Averages', fontsize=14, fontweight='bold')
ax.set_xlabel('Vote Average (1–10)')
ax.set_ylabel('Count')
ax.legend()
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(FIGS + 'fig2_vote_hist.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 2 saved — vote average histogram")

# Figure 3 — Correlation Heatmap
num_cols = ['budget', 'revenue', 'runtime', 'popularity',
            'vote_count', 'vote_average', 'num_genres', 'cast_size']
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGS + 'fig3_corr.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 3 saved — correlation heatmap")

# Figure 4 — Budget vs Revenue Scatter
fig, ax = plt.subplots(figsize=(8, 5))
for cat in CAT_ORDER:
    sub = df[df['rating_category'] == cat].sample(300, random_state=42)
    ax.scatter(sub['budget'] / 1e6, sub['revenue'] / 1e6,
               alpha=0.4, s=18, color=COLORS[cat], label=cat)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Budget (M$, log scale)')
ax.set_ylabel('Revenue (M$, log scale)')
ax.set_title('Budget vs Revenue by Rating Category', fontsize=14, fontweight='bold')
ax.legend()
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(FIGS + 'fig4_budget_rev.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 4 saved — budget vs revenue")

# Figure 5 — Genre Stacked Bar
fig, ax = plt.subplots(figsize=(11, 5))
gc = df.groupby(['genre', 'rating_category']).size().unstack(fill_value=0)[CAT_ORDER]
gc = gc.loc[gc.sum(axis=1).sort_values(ascending=False).index]
gc.plot(kind='bar', stacked=True, ax=ax,
        color=[COLORS[c] for c in CAT_ORDER], width=0.7)
ax.set_title('Rating Category Distribution by Genre', fontsize=14, fontweight='bold')
ax.set_xlabel('Genre')
ax.set_ylabel('Count')
ax.legend(title='Category')
ax.spines[['top', 'right']].set_visible(False)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(FIGS + 'fig5_genre.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 5 saved — genre distribution\n")

# STEP 3 — PREPROCESSING

print("=" * 60)
print("STEP 3: Preprocessing")
print("=" * 60)

df2 = df.copy()

# Label encode categorical features
df2['genre_enc'] = LabelEncoder().fit_transform(df2['genre'])
df2['lang_enc']  = LabelEncoder().fit_transform(df2['original_language'])

# Log transformations to reduce right-skew
df2['log_budget']     = np.log1p(df2['budget'])
df2['log_revenue']    = np.log1p(df2['revenue'])
df2['log_popularity'] = np.log1p(df2['popularity'])
df2['log_vote_count'] = np.log1p(df2['vote_count'])

# Feature engineering
df2['profit_ratio'] = df2['revenue'] / (df2['budget'] + 1)   # financial ROI proxy
df2['is_english']   = (df2['original_language'] == 'en').astype(int)
df2['decade']       = (df2['release_year'] // 10) * 10        # temporal bucketing

# Final feature list (15 features)
features = [
    'log_budget', 'log_revenue', 'runtime', 'log_popularity',
    'log_vote_count', 'release_year', 'release_month',
    'genre_enc', 'lang_enc', 'num_genres', 'num_companies',
    'cast_size', 'profit_ratio', 'is_english', 'decade'
]

feat_names_clean = [
    'Log Budget', 'Log Revenue', 'Runtime', 'Log Popularity',
    'Log Vote Count', 'Release Year', 'Release Month',
    'Genre', 'Language', 'Num Genres', 'Num Companies',
    'Cast Size', 'Profit Ratio', 'Is English', 'Decade'
]

# Encode target
le_target = LabelEncoder()
df2['target'] = le_target.fit_transform(df2['rating_category'])
class_names = list(le_target.classes_)  # ['Bad', 'Good', 'Mid'] — alphabetical

X = df2[features].values
y = df2['target'].values

# Stratified 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Features         : {len(features)}")
print(f"Class labels     : {class_names}\n")

# STEP 4 — MANUAL 5-FOLD STRATIFIED CROSS-VALIDATION HELPER
# Each fold trains a fresh model instance

def manual_cv(model_cls, params, X, y, cv=5):
    """
    Runs stratified k-fold cross-validation by manually instantiating a
    new model for each fold.  Returns an array of per-fold accuracy scores.
    """
    kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y), 1):
        model = model_cls(**params)
        model.fit(X[tr_idx], y[tr_idx])
        acc = accuracy_score(y[val_idx], model.predict(X[val_idx]))
        scores.append(acc)
        print(f"  Fold {fold}: {acc:.4f}")
    return np.array(scores)

# STEP 5 — RANDOM FOREST
# Hyperparameters: n_estimators=100, max_depth=12, min_samples_leaf=5

print("=" * 60)
print("STEP 5: Random Forest")
print("=" * 60)

RF_PARAMS = dict(n_estimators=100, max_depth=12,
                 min_samples_leaf=5, random_state=42)

rf = RandomForestClassifier(**RF_PARAMS)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)

print(f"Test Accuracy: {rf_acc:.4f}")
print("\n5-Fold Cross-Validation:")
rf_cv = manual_cv(RandomForestClassifier, RF_PARAMS, X_train, y_train)
print(f"CV Mean: {rf_cv.mean():.4f}  Std: {rf_cv.std():.4f}")
print("\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=class_names))

# STEP 6 — GRADIENT BOOSTING
# Hyperparameters: n_estimators=100, max_depth=4, learning_rate=0.1

print("=" * 60)
print("STEP 6: Gradient Boosting")
print("=" * 60)

GB_PARAMS = dict(n_estimators=100, max_depth=4,
                 learning_rate=0.1, random_state=42)

gb = GradientBoostingClassifier(**GB_PARAMS)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_acc  = accuracy_score(y_test, gb_pred)

print(f"Test Accuracy: {gb_acc:.4f}")
print("\n5-Fold Cross-Validation:")
gb_cv = manual_cv(GradientBoostingClassifier, GB_PARAMS, X_train, y_train)
print(f"CV Mean: {gb_cv.mean():.4f}  Std: {gb_cv.std():.4f}")
print("\nClassification Report:")
print(classification_report(y_test, gb_pred, target_names=class_names))

# STEP 7 — RESULTS FIGURES (3 figures)

print("=" * 60)
print("STEP 7: Generating results figures")
print("=" * 60)

# Figure 6 — Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, pred, title in zip(axes,
                            [rf_pred, gb_pred],
                            ['Random Forest', 'Gradient Boosting']):
    cm   = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{title}\nAccuracy: {accuracy_score(y_test, pred):.4f}',
                 fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGS + 'fig6_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 6 saved — confusion matrices")

# Figure 7 — Feature Importances
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, model, title in zip(axes,
                              [rf, gb],
                              ['Random Forest', 'Gradient Boosting']):
    imp     = model.feature_importances_
    top_idx = np.argsort(imp)[::-1][:10][::-1]
    ax.barh([feat_names_clean[i] for i in top_idx],
            imp[top_idx],
            color='#3498db', edgecolor='white', linewidth=0.5)
    ax.set_title(f'{title}\nTop 10 Feature Importances',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Importance')
    ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(FIGS + 'fig7_importances.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 7 saved — feature importances")

# Figure 8 — CV Boxplot
fig, ax = plt.subplots(figsize=(7, 4))
bp = ax.boxplot([rf_cv, gb_cv],
                labels=['Random Forest', 'Gradient Boosting'],
                patch_artist=True,
                medianprops={'color': 'black', 'linewidth': 2})
for patch, color in zip(bp['boxes'], ['#3498db', '#e67e22']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('5-Fold Cross-Validation Accuracy Comparison',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy')
ax.set_ylim(0.4, 0.8)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(FIGS + 'fig8_cv.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 8 saved — CV boxplot\n")

# STEP 8 — SAVE METRICS

print("=" * 60)
print("STEP 8: Saving metrics")
print("=" * 60)

rf_report = classification_report(y_test, rf_pred,
                                   target_names=class_names, output_dict=True)
gb_report = classification_report(y_test, gb_pred,
                                   target_names=class_names, output_dict=True)

metrics = {
    'rf_acc':      round(rf_acc, 4),
    'rf_cv_mean':  round(float(rf_cv.mean()), 4),
    'rf_cv_std':   round(float(rf_cv.std()),  4),
    'rf_cv_scores':[round(float(s), 4) for s in rf_cv],
    'gb_acc':      round(gb_acc, 4),
    'gb_cv_mean':  round(float(gb_cv.mean()), 4),
    'gb_cv_std':   round(float(gb_cv.std()),  4),
    'gb_cv_scores':[round(float(s), 4) for s in gb_cv],
    'rf_report':   rf_report,
    'gb_report':   gb_report,
    'rf_imp':      [round(float(v), 4) for v in rf.feature_importances_],
    'gb_imp':      [round(float(v), 4) for v in gb.feature_importances_],
    'n_train':     int(X_train.shape[0]),
    'n_test':      int(X_test.shape[0]),
    'n_features':  len(features),
    'class_names': class_names,
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("metrics.json saved.")
print("\n" + "=" * 60)
print("Pipeline complete! All 8 figures and metrics.json saved.")
print("=" * 60)
