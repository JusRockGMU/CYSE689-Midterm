"""
Script 07: Feature Audit (Leakage checks, importance, and influence)
Generates:
- reports/metrics/feature_audit_overview.csv
- reports/metrics/feature_importance_lr.csv
- reports/metrics/feature_importance_svm.csv
- reports/metrics/feature_importance_dl.csv
- reports/figures/corr_heatmap_top.png
- reports/figures/importance_lr.png
- reports/figures/importance_svm.png
- reports/figures/importance_dl.png
- reports/feature_audit_summary.txt
"""

import json
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import torch
import torch.nn as nn

# -----------------------------
# Utility: DL Model definition
# -----------------------------
class PhishingDetector(nn.Module):
    def __init__(self, input_size, hidden_layers, dropout_rate):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout_rate)]
            prev = h
        layers += [nn.Linear(prev, 1), nn.Sigmoid()]
        # Match training script attribute name to load state_dict
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)

# -----------------------------
# Load config and data
# -----------------------------

def load_cfg():
    with open(Path('config/config.yaml'), 'r') as f:
        return yaml.safe_load(f)

def load_splits(cfg):
    train = pd.read_csv(cfg['train_deep_learning']['input_train'])
    val = pd.read_csv(cfg['train_deep_learning']['input_val'])
    # Ensure binary target
    y_train = train['Label'].map({'Legitimate':0, 'Phishing':1})
    y_val = val['Label'].map({'Legitimate':0, 'Phishing':1})
    X_train = train.drop(columns=['Label']).select_dtypes(include=[np.number])
    X_val = val.drop(columns=['Label']).select_dtypes(include=[np.number])
    return X_train, y_train, X_val, y_val

# -----------------------------
# Leakage heuristics and overview
# -----------------------------

def compute_overview(X_train, y_train):
    overview = []
    y = y_train.values
    for col in X_train.columns:
        x = X_train[col].values
        missing = np.mean(pd.isna(x))
        nunique = pd.Series(x).nunique(dropna=True)
        is_constant = (nunique <= 1)
        # correlation (point-biserial for numeric vs binary)
        try:
            corr = pointbiserialr(y, x)[0]
        except Exception:
            corr = np.nan
        overview.append({
            'feature': col,
            'missing_rate': float(missing),
            'nunique': int(nunique),
            'is_constant': bool(is_constant),
            'pointbiserial_corr': float(corr) if pd.notna(corr) else np.nan,
        })
    df = pd.DataFrame(overview)
    return df

def duplicate_and_highcorr_checks(X_train, corr_threshold=0.95):
    # Duplicates
    duplicates = []
    cols = list(X_train.columns)
    seen = {}
    for c in cols:
        key = tuple(np.round(X_train[c].fillna(0).values, 10))
        if key in seen:
            duplicates.append((seen[key], c))
        else:
            seen[key] = c
    # High correlation pairs
    corr = X_train.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_pairs = [(i, j, upper.loc[i, j]) for i in upper.index for j in upper.columns if pd.notna(upper.loc[i, j]) and upper.loc[i, j] >= corr_threshold]
    return duplicates, high_pairs, corr

# -----------------------------
# Feature importance per model
# -----------------------------

def importance_logreg(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xv = scaler.transform(X_val)
    model = LogisticRegression(max_iter=1000, solver='lbfgs')
    model.fit(Xtr, y_train)
    coef = np.abs(model.coef_[0])
    # Permutation importance on validation for robustness
    pi = permutation_importance(model, Xv, y_val, scoring='accuracy', n_repeats=10, random_state=42)
    return coef, pi.importances_mean

def importance_svm(X_train, y_train, X_val, y_val):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xv = scaler.transform(X_val)
    model = SVC(kernel='rbf', probability=False, random_state=42)
    model.fit(Xtr, y_train)
    # Use permutation importance (SVM lacks coeffs)
    pi = permutation_importance(model, Xv, y_val, scoring='accuracy', n_repeats=10, random_state=42)
    return pi.importances_mean

@torch.no_grad()
def dl_predict(model, scaler, X):
    Xs = scaler.transform(X)
    t = torch.FloatTensor(Xs)
    p = model(t).numpy().reshape(-1)
    return (p >= 0.5).astype(int)

def importance_dl(cfg, X_train, y_train, X_val, y_val):
    # Load trained DL model and scaler if available
    model_dir = Path(cfg['train_deep_learning']['output_dir'])
    model_path = model_dir / cfg['train_deep_learning']['model_filename']
    scaler_path = model_dir / cfg['train_deep_learning']['scaler_filename']
    if not model_path.exists() or not scaler_path.exists():
        return None  # skip if not trained yet
    scaler = joblib.load(scaler_path)
    input_size = X_train.shape[1]
    h = cfg['train_deep_learning']['hidden_layers']
    d = cfg['train_deep_learning']['dropout_rate']
    model = PhishingDetector(input_size, h, d)
    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state)
    model.eval()
    # Baseline accuracy
    base_pred = dl_predict(model, scaler, X_val)
    base_acc = accuracy_score(y_val, base_pred)
    importances = []
    rng = np.random.default_rng(42)
    Xv = X_val.copy().reset_index(drop=True)
    for col in Xv.columns:
        Xp = Xv.copy()
        Xp[col] = rng.permutation(Xp[col].values)
        pred = dl_predict(model, scaler, Xp)
        acc = accuracy_score(y_val, pred)
        importances.append(base_acc - acc)
    return np.array(importances)

# -----------------------------
# Mutual information
# -----------------------------

def compute_mutual_info(X_train, y_train):
    mi = mutual_info_classif(X_train.fillna(0), y_train, random_state=42)
    return mi

# -----------------------------
# Plot helpers
# -----------------------------

def plot_top_importances(names, values, title, outpath, top_k=25):
    order = np.argsort(values)[::-1][:top_k]
    plt.figure(figsize=(10, max(5, int(top_k*0.4))))
    sns.barplot(x=values[order], y=np.array(names)[order], orient='h', color='steelblue')
    plt.title(title)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

# -----------------------------
# Main
# -----------------------------

def main():
    print("="*70)
    print("FEATURE AUDIT: Leakage, Importance, Influence")
    print("="*70)

    cfg = load_cfg()
    X_train, y_train, X_val, y_val = load_splits(cfg)
    out_metrics = Path('reports/metrics'); out_metrics.mkdir(parents=True, exist_ok=True)
    out_fig = Path('reports/figures'); out_fig.mkdir(parents=True, exist_ok=True)
    
    # Output paths for conditional reuse
    lr_csv = out_metrics / 'feature_importance_lr.csv'
    svm_csv = out_metrics / 'feature_importance_svm.csv'
    dl_csv = out_metrics / 'feature_importance_dl.csv'

    # Overview
    print("\nComputing overview and leakage heuristics...")
    overview_df = compute_overview(X_train, y_train)
    mi = compute_mutual_info(X_train, y_train)
    overview_df['mutual_info'] = mi
    dups, highcorr, corr_mat = duplicate_and_highcorr_checks(X_train)
    overview_df.to_csv(out_metrics / 'feature_audit_overview.csv', index=False)

    # Correlation heatmap (top 30 by MI)
    top_feats = overview_df.sort_values('mutual_info', ascending=False)['feature'].head(30).tolist()
    plt.figure(figsize=(12,10))
    sns.heatmap(X_train[top_feats].corr().abs(), cmap='viridis', vmin=0, vmax=1)
    plt.title('Correlation heatmap (top 30 by mutual information)')
    plt.tight_layout()
    plt.savefig(out_fig / 'corr_heatmap_top.png', dpi=300)
    plt.close()

    # Model importances
    print("\nEstimating feature importance: Logistic Regression...")
    if lr_csv.exists():
        print("  [Skip] Using existing LR importance at", lr_csv)
        lr_df = pd.read_csv(lr_csv)
    else:
        lr_coef, lr_perm = importance_logreg(X_train, y_train, X_val, y_val)
        lr_df = pd.DataFrame({'feature': X_train.columns, 'coef_abs': lr_coef, 'perm_importance': lr_perm})
        lr_df.to_csv(lr_csv, index=False)
    plot_top_importances(lr_df['feature'].values, lr_df['perm_importance'].values,
                         'Permutation Importance (Logistic Regression)', out_fig / 'importance_lr.png')

    print("Estimating feature importance: SVM (permutation)...")
    if svm_csv.exists():
        print("  [Skip] Using existing SVM importance at", svm_csv)
        svm_df = pd.read_csv(svm_csv)
    else:
        svm_perm = importance_svm(X_train, y_train, X_val, y_val)
        svm_df = pd.DataFrame({'feature': X_train.columns, 'perm_importance': svm_perm})
        svm_df.to_csv(svm_csv, index=False)
    plot_top_importances(svm_df['feature'].values, svm_df['perm_importance'].values,
                         'Permutation Importance (SVM)', out_fig / 'importance_svm.png')

    print("Estimating feature importance: Deep Learning (permutation)...")
    dl_perm = importance_dl(cfg, X_train, y_train, X_val, y_val)
    if dl_perm is not None:
        dl_df = pd.DataFrame({'feature': X_train.columns, 'perm_importance': dl_perm})
        dl_df.to_csv(out_metrics / 'feature_importance_dl.csv', index=False)
        plot_top_importances(dl_df['feature'].values, dl_df['perm_importance'].values,
                             'Permutation Importance (Deep Learning)', out_fig / 'importance_dl.png')
    else:
        print("  [Skip] DL model artifacts not found; run make train-dl first if desired.")

    # Write summary
    print("\nWriting summary report...")
    lines = []
    lines.append("="*70)
    lines.append("FEATURE AUDIT SUMMARY")
    lines.append("="*70)
    lines.append("")
    lines.append(f"Total numeric features analyzed: {X_train.shape[1]}")
    lines.append(f"Constant features: {int(overview_df['is_constant'].sum())}")
    lines.append(f"High-correlation pairs (|r|>=0.95): {len(highcorr)}")
    if dups:
        lines.append(f"Duplicate feature pairs: {len(dups)}")
    lines.append("")
    # Top by MI
    mi_top = overview_df.sort_values('mutual_info', ascending=False).head(10)
    lines.append("Top 10 features by mutual information:")
    for _, r in mi_top.iterrows():
        lines.append(f"  - {r['feature']}: MI={r['mutual_info']:.4f}, corr={r['pointbiserial_corr']:.3f}")
    # Top by LR permutation
    lines.append("")
    lines.append("Top 10 features by LR permutation importance:")
    for _, r in lr_df.sort_values('perm_importance', ascending=False).head(10).iterrows():
        lines.append(f"  - {r['feature']}: {r['perm_importance']:.5f}")
    # SVM top
    lines.append("")
    lines.append("Top 10 features by SVM permutation importance:")
    for _, r in svm_df.sort_values('perm_importance', ascending=False).head(10).iterrows():
        lines.append(f"  - {r['feature']}: {r['perm_importance']:.5f}")
    # DL top
    if dl_perm is not None:
        dl_df_sorted = pd.DataFrame({'feature': X_train.columns, 'perm_importance': dl_perm}).sort_values('perm_importance', ascending=False).head(10)
        lines.append("")
        lines.append("Top 10 features by DL permutation importance:")
        for _, r in dl_df_sorted.iterrows():
            lines.append(f"  - {r['feature']}: {r['perm_importance']:.5f}")

    # Leakage heuristics
    lines.append("")
    lines.append("Leakage heuristics (manual review suggested):")
    lines.append("  - Features with extremely high correlation to label (|r|>0.98)")
    sus = overview_df[overview_df['pointbiserial_corr'].abs() > 0.98]['feature'].tolist()
    if sus:
        for f in sus:
            lines.append(f"    • {f}")
    else:
        lines.append("    • None detected by correlation threshold")
    lines.append("  - Highly collinear pairs (|r|>=0.95) — consider dropping one of each pair")
    for i, j, r in highcorr[:20]:
        lines.append(f"    • {i} ~ {j} (r={r:.3f})")
    lines.append("  - Duplicated columns (exact matches)")
    for a, b in dups[:20]:
        lines.append(f"    • {a} == {b}")

    summary_path = Path('reports/feature_audit_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("\n".join(lines))

    print("\nOutputs:")
    print("  - reports/metrics/feature_audit_overview.csv")
    print("  - reports/metrics/feature_importance_lr.csv")
    print("  - reports/metrics/feature_importance_svm.csv")
    print("  - reports/metrics/feature_importance_dl.csv (if DL model found)")
    print("  - reports/figures/corr_heatmap_top.png")
    print("  - reports/figures/importance_lr.png")
    print("  - reports/figures/importance_svm.png")
    print("  - reports/figures/importance_dl.png (if DL model found)")
    print("  - reports/feature_audit_summary.txt")

    print("\n✓ Feature audit complete!")

if __name__ == '__main__':
    main()
