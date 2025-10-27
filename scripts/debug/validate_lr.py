"""
Debug Script: Validate Logistic Regression Model
Performs sanity checks and validation to ensure model results are legitimate.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import joblib

def load_trained_model():
    """Load the trained model and scaler."""
    model_path = Path("models/logistic_regression/logistic_regression_model.joblib")
    scaler_path = Path("models/logistic_regression/scaler.joblib")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler

def load_data():
    """Load training and validation data."""
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    
    # Keep only numeric columns
    X_train = train_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
    y_train = train_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    X_val = val_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
    y_val = val_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    return X_train, X_val, y_train, y_val

def check_baseline_performance(y_train, y_val):
    """Check random and majority class baselines."""
    print("="*60)
    print("BASELINE CHECKS")
    print("="*60)
    
    # Majority class baseline
    majority_class = y_train.mode()[0]
    majority_pred_train = [majority_class] * len(y_train)
    majority_pred_val = [majority_class] * len(y_val)
    
    majority_acc_train = accuracy_score(y_train, majority_pred_train)
    majority_acc_val = accuracy_score(y_val, majority_pred_val)
    
    print(f"\nMajority Class Baseline:")
    print(f"  Train Accuracy: {majority_acc_train:.4f}")
    print(f"  Val Accuracy:   {majority_acc_val:.4f}")
    print(f"  (Always predicts class {majority_class})")
    
    # Random baseline
    print(f"\nRandom Baseline:")
    print(f"  Expected Accuracy: ~0.5000")
    print(f"  (50% for binary classification)")

def analyze_feature_importance(model, feature_names):
    """Analyze and display feature importance."""
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    # Get coefficients
    coefficients = model.coef_[0]
    
    # Create dataframe with features and their absolute coefficients
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients,
        'Abs_Coefficient': np.abs(coefficients)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print(f"\nTop 10 Most Important Features:")
    print("-"*60)
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['Feature']:<30} | Coef: {row['Coefficient']:>8.4f}")
    
    print(f"\nBottom 5 Least Important Features:")
    print("-"*60)
    for idx, row in feature_importance.tail(5).iterrows():
        print(f"  {row['Feature']:<30} | Coef: {row['Coefficient']:>8.4f}")
    
    return feature_importance

def test_reduced_features(X_train, X_val, y_train, y_val, feature_importance):
    """Test model with only top N features."""
    print("\n" + "="*60)
    print("REDUCED FEATURE TEST")
    print("="*60)
    
    for n_features in [5, 10, 20]:
        top_features = feature_importance.head(n_features)['Feature'].tolist()
        
        X_train_reduced = X_train[top_features]
        X_val_reduced = X_val[top_features]
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_reduced)
        X_val_scaled = scaler.transform(X_val_reduced)
        
        # Train
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_acc = model.score(X_train_scaled, y_train)
        val_acc = model.score(X_val_scaled, y_val)
        
        print(f"\nWith Top {n_features} Features:")
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Val Accuracy:   {val_acc:.4f}")

def cross_validation_check(X_train, y_train):
    """Perform cross-validation to check consistency."""
    print("\n" + "="*60)
    print("CROSS-VALIDATION CHECK")
    print("="*60)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 5-fold cross-validation
    model = LogisticRegression(random_state=42, max_iter=1000)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    print(f"\n5-Fold Cross-Validation Scores:")
    for i, score in enumerate(cv_scores, 1):
        print(f"  Fold {i}: {score:.4f}")
    print(f"\nMean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    if cv_scores.std() < 0.01:
        print(f"✓ Low variance - model is consistent")
    else:
        print(f"⚠ High variance - model performance varies significantly")

def check_data_leakage_indicators(X_train, y_train, feature_names):
    """Check for potential data leakage indicators."""
    print("\n" + "="*60)
    print("DATA LEAKAGE INDICATORS")
    print("="*60)
    
    # Check for perfect separation
    perfect_features = []
    for col in feature_names:
        if col in X_train.columns:
            unique_per_class = X_train.groupby(y_train)[col].nunique()
            if (unique_per_class == 1).any():
                perfect_features.append(col)
    
    if perfect_features:
        print(f"\n⚠ Features with perfect class separation:")
        for feat in perfect_features[:5]:
            print(f"  - {feat}")
        print(f"  (Showing max 5, found {len(perfect_features)} total)")
    else:
        print(f"\n✓ No features with perfect class separation found")
    
    # Check for highly correlated features with label
    print(f"\nChecking feature-label correlations...")
    correlations = []
    for col in feature_names:
        if col in X_train.columns:
            corr = X_train[col].corr(y_train)
            if abs(corr) > 0.9:
                correlations.append((col, corr))
    
    if correlations:
        print(f"⚠ Features highly correlated with label (|r| > 0.9):")
        for feat, corr in sorted(correlations, key=lambda x: abs(x[1]), reverse=True)[:5]:
            print(f"  - {feat}: {corr:.4f}")
    else:
        print(f"✓ No features with correlation > 0.9 to label")

def main():
    """Main validation function."""
    print("="*60)
    print("LOGISTIC REGRESSION MODEL VALIDATION")
    print("="*60)
    
    # Load model and data
    print("\nLoading model and data...")
    model, scaler = load_trained_model()
    X_train, X_val, y_train, y_val = load_data()
    feature_names = X_train.columns.tolist()
    print(f"✓ Loaded model and data")
    print(f"  Features: {len(feature_names)}")
    print(f"  Train samples: {len(X_train):,}")
    print(f"  Val samples: {len(X_val):,}")
    
    # Run validation checks
    check_baseline_performance(y_train, y_val)
    
    feature_importance = analyze_feature_importance(model, feature_names)
    
    test_reduced_features(X_train, X_val, y_train, y_val, feature_importance)
    
    cross_validation_check(X_train, y_train)
    
    check_data_leakage_indicators(X_train, y_train, feature_names)
    
    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)
    print("\nRecommendations:")
    print("  1. Review top features - do they make sense?")
    print("  2. Check if reduced features still perform well")
    print("  3. Look for any data leakage indicators")
    print("  4. Consider testing on unseen test set")

if __name__ == "__main__":
    main()
