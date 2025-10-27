"""
Script 03b: Train SVM Model
Trains a Support Vector Machine classifier for phishing detection.
"""

import yaml
import json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import time

def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_data(train_path, val_path):
    """Load training and validation data."""
    print(f"Loading data...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    # Separate features and labels
    # Drop Label column and any non-numeric columns (URL, Domain, TLD, etc.)
    X_train = train_df.drop('Label', axis=1, errors='ignore')
    X_train = X_train.select_dtypes(include=[np.number])  # Keep only numeric columns
    
    y_train = train_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    X_val = val_df.drop('Label', axis=1, errors='ignore')
    X_val = X_val.select_dtypes(include=[np.number])  # Keep only numeric columns
    
    y_val = val_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    print(f"✓ Train set: {len(X_train):,} samples, {X_train.shape[1]} features")
    print(f"✓ Val set: {len(X_val):,} samples")
    
    return X_train, X_val, y_train, y_val

def scale_features(X_train, X_val):
    """Scale features using StandardScaler."""
    print(f"\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    print(f"✓ Features scaled using StandardScaler")
    
    return X_train_scaled, X_val_scaled, scaler

def train_model(X_train, y_train, config):
    """Train SVM model."""
    print(f"\n" + "-"*60)
    print("Training SVM Model")
    print("-"*60)
    print(f"Hyperparameters:")
    print(f"  C: {config['C']}")
    print(f"  kernel: {config['kernel']}")
    print(f"  gamma: {config['gamma']}")
    print(f"  random_state: {config['random_state']}")
    
    model = SVC(
        C=config['C'],
        kernel=config['kernel'],
        gamma=config['gamma'],
        random_state=config['random_state'],
        probability=True  # Enable probability estimates for ROC AUC
    )
    
    print(f"\nTraining started...")
    print(f"⚠ Note: SVM training may take several minutes with large datasets...")
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    print(f"✓ Training completed in {train_time:.2f} seconds")
    
    return model, train_time

def evaluate_model(model, X_train, X_val, y_train, y_val):
    """Evaluate model on training and validation sets."""
    print(f"\n" + "-"*60)
    print("Model Evaluation")
    print("-"*60)
    
    # Training set evaluation
    print(f"\nEvaluating on training set...")
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1]
    
    train_metrics = {
        'accuracy': accuracy_score(y_train, y_train_pred),
        'precision': precision_score(y_train, y_train_pred),
        'recall': recall_score(y_train, y_train_pred),
        'f1': f1_score(y_train, y_train_pred),
        'roc_auc': roc_auc_score(y_train, y_train_proba)
    }
    
    print(f"\nTraining Set Performance:")
    print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"  Precision: {train_metrics['precision']:.4f}")
    print(f"  Recall:    {train_metrics['recall']:.4f}")
    print(f"  F1 Score:  {train_metrics['f1']:.4f}")
    print(f"  ROC AUC:   {train_metrics['roc_auc']:.4f}")
    
    # Validation set evaluation
    print(f"\nEvaluating on validation set...")
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred),
        'recall': recall_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred),
        'roc_auc': roc_auc_score(y_val, y_val_proba)
    }
    
    print(f"\nValidation Set Performance:")
    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1 Score:  {val_metrics['f1']:.4f}")
    print(f"  ROC AUC:   {val_metrics['roc_auc']:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_val_pred)
    print(f"\nConfusion Matrix (Validation):")
    print(f"  TN: {cm[0][0]:,}  FP: {cm[0][1]:,}")
    print(f"  FN: {cm[1][0]:,}  TP: {cm[1][1]:,}")
    
    # Model info
    print(f"\nModel Info:")
    print(f"  Number of support vectors: {len(model.support_)}")
    
    return train_metrics, val_metrics

def save_model_and_metrics(model, scaler, X_val, y_val, train_metrics, val_metrics, train_time, config):
    """Save model, scaler, and metrics."""
    print(f"\n" + "-"*60)
    print("Saving Model and Metrics")
    print("-"*60)
    
    # Create output directories
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_dir = Path(config['metrics_dir'])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = output_dir / config['model_filename']
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path.absolute()}")
    
    # Save scaler
    scaler_path = output_dir / config['scaler_filename']
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved: {scaler_path.absolute()}")
    
    # Get confusion matrix for saving
    X_val_scaled = scaler.transform(X_val)
    y_val_pred = model.predict(X_val_scaled)
    cm = confusion_matrix(y_val, y_val_pred)
    
    # Per-class metrics
    per_class_metrics = {
        'class_0_legitimate': {
            'precision': precision_score(y_val, y_val_pred, pos_label=0),
            'recall': recall_score(y_val, y_val_pred, pos_label=0),
            'f1': f1_score(y_val, y_val_pred, pos_label=0)
        },
        'class_1_phishing': {
            'precision': precision_score(y_val, y_val_pred, pos_label=1),
            'recall': recall_score(y_val, y_val_pred, pos_label=1),
            'f1': f1_score(y_val, y_val_pred, pos_label=1)
        }
    }
    
    # Save metrics
    metrics = {
        'model': 'SVM',
        'train_time_seconds': train_time,
        'num_support_vectors': int(len(model.support_)),
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'confusion_matrix': {
            'true_negatives': int(cm[0][0]),
            'false_positives': int(cm[0][1]),
            'false_negatives': int(cm[1][0]),
            'true_positives': int(cm[1][1])
        },
        'per_class_metrics': per_class_metrics,
        'hyperparameters': {
            'C': config['C'],
            'kernel': config['kernel'],
            'gamma': config['gamma'],
            'random_state': config['random_state']
        }
    }
    
    metrics_path = metrics_dir / config['metrics_filename']
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved: {metrics_path.absolute()}")

def train_svm():
    """Main training function."""
    print("="*60)
    print("SVM Training")
    print("="*60)
    
    # Load config
    config = load_config()
    cfg = config['train_svm']
    
    # Load data
    X_train, X_val, y_train, y_val = load_data(
        cfg['input_train'],
        cfg['input_val']
    )
    
    # Scale features
    X_train_scaled, X_val_scaled, scaler = scale_features(X_train, X_val)
    
    # Train model
    model, train_time = train_model(X_train_scaled, y_train, cfg)
    
    # Evaluate model
    train_metrics, val_metrics = evaluate_model(
        model, X_train_scaled, X_val_scaled, y_train, y_val
    )
    
    # Save everything
    save_model_and_metrics(model, scaler, X_val, y_val, train_metrics, val_metrics, train_time, cfg)
    
    print("\n" + "="*60)
    print("✓ SVM training complete!")
    print("="*60)

if __name__ == "__main__":
    train_svm()
