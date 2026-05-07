import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap

from collections import Counter
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel

# ============================================================
# 1. DATA LOADING AND INITIAL CLEANUP
# ============================================================
file_path = '1genetic_AD.xlsx'

try:
    df = pd.read_excel(file_path)
except:
    df = pd.read_csv('1genetic_AD.csv', encoding='latin1')

# Binary target: 0 = Control, 1 = Alzheimer (Incipient + Moderate + Severe)
y = df['!Sample_title'].apply(lambda x: 0 if 'Control' in str(x) else 1)

# Remove non-genetic / identifier columns
X = df.drop([c for c in ['Patient', '!Sample_title', 'ID_REF'] if c in df.columns], axis=1)

# Force numeric
X = X.apply(pd.to_numeric, errors='coerce')

# ============================================================
# 2. EDA - CLASS DISTRIBUTION
# ============================================================
plt.figure(figsize=(8, 6))
sns.countplot(
    x=df['!Sample_title'],
    order=['Control', 'Incipient', 'Moderate', 'Severe'],
    palette='viridis'
)
plt.title('Distribution of Diagnostic Groups (Genomic Dataset)')
plt.xlabel('Clinical Status')
plt.ylabel('Patient Count')
plt.tight_layout()
plt.savefig('genomic_class_distribution_by_stage.png', dpi=300)
plt.show()

plt.figure(figsize=(6, 5))
sns.countplot(x=y, palette='magma')
plt.title('Binary Target Distribution (Control vs Alzheimer)')
plt.xlabel('Target Class')
plt.ylabel('Patient Count')
plt.tight_layout()
plt.savefig('genomic_binary_distribution.png', dpi=300)
plt.show()

print("Binary target distribution:")
print(y.value_counts())

# ============================================================
# 3. EDA - MISSING VALUES
# ============================================================
sns.set_theme(style="whitegrid")

missing_values = X.isnull().sum()
missing_values = missing_values[missing_values > 0]

print(f"Total missing values in genomic matrix: {missing_values.sum()}")



print(df.info())
print(X.describe())

# ============================================================
# 4. LOOCV PIPELINE: LASSO -> XGBOOST -> SHAP
# ============================================================
print("\n--- [PHASE 1] LOOCV: LASSO + XGBOOST + SHAP ---")

loo = LeaveOneOut()

# Performance storage
y_true_all = []
y_pred_all = []
y_prob_all = []

# Stability / interpretability storage
selection_counter = Counter()
shap_importance_runs = []
test_shap_rows = []
test_data_rows = []

# Optional: store fold summaries
fold_summaries = []

for fold_idx, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Imputation (train only)
    imputer = SimpleImputer(strategy='median')
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    # Scaling (train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # LASSO feature selection (train only)
    lasso = LogisticRegression(
        penalty='l1',
        solver='liblinear',
        C=0.5,
        random_state=fold_idx,
        max_iter=5000
    )
    lasso.fit(X_train_scaled, y_train)

    selector = SelectFromModel(lasso, prefit=True)

    X_train_sel = selector.transform(X_train_scaled)
    X_test_sel = selector.transform(X_test_scaled)

    selected_features = X.columns[selector.get_support()]

    # If no gene is selected, skip fold safely
    if len(selected_features) == 0:
        print(f"Fold {fold_idx}: no genes selected by LASSO. Fold skipped.")
        continue

    # Track selection frequency
    selection_counter.update(selected_features)

    # Class imbalance on training only
    pos_count = (y_train == 1).sum()
    neg_count = (y_train == 0).sum()
    scale_weight = neg_count / pos_count if pos_count > 0 else 1.0

    # XGBoost model
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        scale_pos_weight=scale_weight,
        random_state=fold_idx,
        eval_metric='logloss'
    )
    model.fit(X_train_sel, y_train)

    # Prediction on held-out subject
    y_pred = model.predict(X_test_sel)[0]
    y_prob = model.predict_proba(X_test_sel)[:, 1][0]

    y_true_all.append(y_test.iloc[0])
    y_pred_all.append(y_pred)
    y_prob_all.append(y_prob)

    # SHAP on the held-out subject
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test_sel)  # shape: (1, n_selected_features)

    # Mean absolute SHAP importance for this fold
    shap_importance_runs.append(
        pd.Series(np.abs(sv).mean(axis=0), index=selected_features)
    )

    # Store per-subject SHAP row aligned to selected features
    shap_row = pd.Series(sv[0], index=selected_features)
    data_row = pd.Series(X_test_sel[0], index=selected_features)

    test_shap_rows.append(shap_row)
    test_data_rows.append(data_row)

    # Save fold summary
    fold_summaries.append({
        'fold': fold_idx,
        'true_label': y_test.iloc[0],
        'pred_label': y_pred,
        'pred_prob': y_prob,
        'n_selected_features': len(selected_features)
    })

# ============================================================
# 5. LOOCV PERFORMANCE
# ============================================================
print("\n--- LOOCV PERFORMANCE ---")

accuracy_loocv = accuracy_score(y_true_all, y_pred_all)
f1_loocv = f1_score(y_true_all, y_pred_all)

# AUC requires both classes present in y_true_all
auc_loocv = roc_auc_score(y_true_all, y_prob_all)

print(f"LOOCV Accuracy: {accuracy_loocv:.4f}")
print(f"LOOCV ROC AUC: {auc_loocv:.4f}")
print(f"LOOCV F1 Score: {f1_loocv:.4f}")
print("\nClassification Report (LOOCV):")
print(classification_report(y_true_all, y_pred_all))

# Save fold-level predictions
loocv_predictions_df = pd.DataFrame({
    'y_true': y_true_all,
    'y_pred': y_pred_all,
    'y_prob': y_prob_all
})
loocv_predictions_df.to_csv('genomic_loocv_predictions.csv', index=False)

# ============================================================
# 6. FEATURE SELECTION FREQUENCY
# ============================================================
print("\n--- FEATURE SELECTION FREQUENCY ---")

selection_freq_df = pd.DataFrame.from_dict(selection_counter, orient='index', columns=['count'])
selection_freq_df.index.name = 'gene'
selection_freq_df = selection_freq_df.sort_values('count', ascending=False)
selection_freq_df['frequency'] = selection_freq_df['count'] / len(y_true_all)

print(selection_freq_df.head(20))
selection_freq_df.to_csv('genomic_loocv_selection_frequency.csv')

plt.figure(figsize=(10, 8))
selection_freq_df.head(15).sort_values('count').plot(kind='barh', legend=False, color='steelblue')
plt.title('Top 15 Genes by LASSO Selection Frequency (LOOCV)')
plt.xlabel('Number of LOOCV Folds Selected')
plt.tight_layout()
plt.savefig('genomic_loocv_selection_frequency_top15.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================
# 7. CONSENSUS SHAP BAR PLOT
# ============================================================
print("\n--- CONSENSUS SHAP BAR PLOT ---")

stability_df = pd.concat(shap_importance_runs, axis=1).fillna(0)
mean_stab = stability_df.mean(axis=1).sort_values(ascending=False)

print("Top 10 Genes by Consensus Mean Absolute SHAP:")
print(mean_stab.head(10))

top_stable_features = mean_stab.head(10).index.tolist()

plt.figure(figsize=(10, 8))
mean_stab.head(15).sort_values().plot(kind='barh', color='salmon')
plt.title("Consensus Gene Importance Across LOOCV Folds")
plt.xlabel("Mean Absolute SHAP Value")
plt.tight_layout()
plt.savefig('genomic_loocv_shap_bar_consensus.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================
# 8. AGGREGATED SHAP DOT PLOT
# ============================================================
print("\n--- AGGREGATED SHAP DOT PLOT ---")

# Align per-fold single-subject SHAP rows to top stable genes
aligned_shap_df = pd.DataFrame(test_shap_rows).fillna(0)
aligned_data_df = pd.DataFrame(test_data_rows).fillna(0)

# Keep only top stable genes, inserting zeros where absent
for feat in top_stable_features:
    if feat not in aligned_shap_df.columns:
        aligned_shap_df[feat] = 0
    if feat not in aligned_data_df.columns:
        aligned_data_df[feat] = 0

aligned_shap_df = aligned_shap_df[top_stable_features]
aligned_data_df = aligned_data_df[top_stable_features]

plt.figure(figsize=(10, 8))
shap.summary_plot(
    aligned_shap_df.values,
    aligned_data_df,
    show=False
)
plt.title("Aggregated SHAP Summary Plot Across LOOCV Folds")
plt.tight_layout()
plt.savefig('genomic_loocv_shap_dot_consensus.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================
# 9. OPTIONAL COMPARISON TABLE: SHAP CONSENSUS vs SELECTION FREQUENCY
# ============================================================
print("\n--- COMPARISON TABLE ---")

top10_shap = list(mean_stab.head(10).index)
top10_freq = list(selection_freq_df.head(10).index)

comparison = pd.DataFrame({
    'Consensus_SHAP_Rank': top10_shap,
    'Selection_Frequency_Rank': top10_freq
})

print(comparison)
comparison.to_csv('genomic_loocv_rank_comparison.csv', index=False)

# ============================================================
# 10. OPTIONAL FOLD SUMMARY EXPORT
# ============================================================
fold_summary_df = pd.DataFrame(fold_summaries)
fold_summary_df.to_csv('genomic_loocv_fold_summary.csv', index=False)

print("\n--- FINAL SUMMARY ---")
print(f"Number of evaluated LOOCV folds: {len(y_true_all)}")
print(f"Number of unique genes selected at least once: {selection_freq_df.shape[0]}")
print(f"Top stable genes (consensus SHAP): {top_stable_features}")