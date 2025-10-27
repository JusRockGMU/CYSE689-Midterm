"""
Script 03c: Train Deep Learning Model
Trains a neural network classifier for phishing detection with detailed logging.
"""

import yaml
import json
import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import time

def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def load_data(train_path, val_path):
    """Load training and validation data."""
    print(f"Loading data...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    # Keep only numeric columns
    X_train = train_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
    y_train = train_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    X_val = val_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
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

class PhishingDetector(nn.Module):
    """Neural network for phishing detection."""
    
    def __init__(self, input_size, hidden_layers, dropout_rate):
        super(PhishingDetector, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Add hidden layers
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

def create_data_loaders(X_train, X_val, y_train, y_val, batch_size):
    """Create PyTorch DataLoaders."""
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val.values).reshape(-1, 1)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

def train_epoch(model, train_loader, criterion, optimizer):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        predicted = (outputs >= 0.5).float()
        correct += (predicted == targets).sum().item()
        total += targets.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy

def validate_epoch(model, val_loader, criterion):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            predicted = (outputs >= 0.5).float()
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy

def train_model(model, train_loader, val_loader, config):
    """Train the model with early stopping and detailed logging."""
    print(f"\n" + "-"*60)
    print("Training Deep Learning Model")
    print("-"*60)
    print(f"Architecture:")
    print(f"  Hidden layers: {config['hidden_layers']}")
    print(f"  Dropout rate: {config['dropout_rate']}")
    print(f"\nHyperparameters:")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Early stopping patience: {config['early_stopping_patience']}")
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # Training history
    history = {
        'epoch': [],
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    print(f"\nTraining started...")
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status'}")
    print("-"*70)
    
    start_time = time.time()
    
    for epoch in range(config['epochs']):
        # Train and validate
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion)
        
        # Log history
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        
        # Check for improvement
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            status = "✓ Best"
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                status = "⚠ Early Stop"
        
        # Print progress
        print(f"{epoch+1:<6} {train_loss:<12.6f} {train_acc:<12.4f} {val_loss:<12.6f} {val_acc:<12.4f} {status}")
        
        # Early stopping
        if patience_counter >= config['early_stopping_patience']:
            print(f"\nEarly stopping triggered after epoch {epoch+1}")
            break
    
    train_time = time.time() - start_time
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f"\n✓ Training completed in {train_time:.2f} seconds")
    print(f"  Total epochs: {len(history['epoch'])}")
    print(f"  Best val loss: {best_val_loss:.6f}")
    
    return model, history, train_time

def evaluate_model(model, X_train, X_val, y_train, y_val):
    """Evaluate model on training and validation sets."""
    print(f"\n" + "-"*60)
    print("Model Evaluation")
    print("-"*60)
    
    model.eval()
    
    with torch.no_grad():
        # Training set
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_pred_proba = model(X_train_tensor).numpy()
        y_train_pred = (y_train_pred_proba >= 0.5).astype(int).flatten()
        
        train_metrics = {
            'accuracy': accuracy_score(y_train, y_train_pred),
            'precision': precision_score(y_train, y_train_pred),
            'recall': recall_score(y_train, y_train_pred),
            'f1': f1_score(y_train, y_train_pred),
            'roc_auc': roc_auc_score(y_train, y_train_pred_proba)
        }
        
        # Validation set
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_pred_proba = model(X_val_tensor).numpy()
        y_val_pred = (y_val_pred_proba >= 0.5).astype(int).flatten()
        
        val_metrics = {
            'accuracy': accuracy_score(y_val, y_val_pred),
            'precision': precision_score(y_val, y_val_pred),
            'recall': recall_score(y_val, y_val_pred),
            'f1': f1_score(y_val, y_val_pred),
            'roc_auc': roc_auc_score(y_val, y_val_pred_proba)
        }
    
    print(f"\nTraining Set Performance:")
    print(f"  Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"  Precision: {train_metrics['precision']:.4f}")
    print(f"  Recall:    {train_metrics['recall']:.4f}")
    print(f"  F1 Score:  {train_metrics['f1']:.4f}")
    print(f"  ROC AUC:   {train_metrics['roc_auc']:.4f}")
    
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
    
    return train_metrics, val_metrics

def save_model_and_metrics(model, scaler, X_val, y_val, history, train_metrics, val_metrics, train_time, config):
    """Save model, scaler, metrics, and training history."""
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
    torch.save(model.state_dict(), model_path)
    print(f"✓ Model saved: {model_path.absolute()}")
    
    # Save scaler
    scaler_path = output_dir / config['scaler_filename']
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved: {scaler_path.absolute()}")
    
    # Save training history (for visualizations)
    history_df = pd.DataFrame(history)
    history_path = metrics_dir / config['history_filename']
    history_df.to_csv(history_path, index=False)
    print(f"✓ Training history saved: {history_path.absolute()}")
    
    # Get confusion matrix for saving
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_pred_proba = model(X_val_tensor).numpy()
        y_val_pred = (y_val_pred_proba >= 0.5).astype(int).flatten()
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
        'model': 'Deep Learning',
        'train_time_seconds': train_time,
        'total_epochs': len(history['epoch']),
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'confusion_matrix': {
            'true_negatives': int(cm[0][0]),
            'false_positives': int(cm[0][1]),
            'false_negatives': int(cm[1][0]),
            'true_positives': int(cm[1][1])
        },
        'per_class_metrics': per_class_metrics,
        'architecture': {
            'hidden_layers': config['hidden_layers'],
            'dropout_rate': config['dropout_rate']
        },
        'hyperparameters': {
            'learning_rate': config['learning_rate'],
            'batch_size': config['batch_size'],
            'epochs': config['epochs'],
            'early_stopping_patience': config['early_stopping_patience'],
            'random_state': config['random_state']
        }
    }
    
    metrics_path = metrics_dir / config['metrics_filename']
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved: {metrics_path.absolute()}")

def train_deep_learning():
    """Main training function."""
    print("="*60)
    print("Deep Learning Training")
    print("="*60)
    
    # Load config
    config = load_config()
    cfg = config['train_deep_learning']
    
    # Set seed for reproducibility
    set_seed(cfg['random_state'])
    
    # Load data
    X_train, X_val, y_train, y_val = load_data(
        cfg['input_train'],
        cfg['input_val']
    )
    
    # Scale features
    X_train_scaled, X_val_scaled, scaler = scale_features(X_train, X_val)
    
    # Create data loaders
    print(f"\nCreating data loaders...")
    train_loader, val_loader = create_data_loaders(
        X_train_scaled, X_val_scaled, y_train, y_val, cfg['batch_size']
    )
    print(f"✓ Data loaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create model
    input_size = X_train.shape[1]
    model = PhishingDetector(input_size, cfg['hidden_layers'], cfg['dropout_rate'])
    print(f"\n✓ Model created")
    print(f"  Input size: {input_size}")
    print(f"  Architecture: {input_size} → {' → '.join(map(str, cfg['hidden_layers']))} → 1")
    
    # Train model
    model, history, train_time = train_model(model, train_loader, val_loader, cfg)
    
    # Evaluate model
    train_metrics, val_metrics = evaluate_model(
        model, X_train_scaled, X_val_scaled, y_train, y_val
    )
    
    # Save everything
    save_model_and_metrics(model, scaler, X_val_scaled, y_val, history, train_metrics, val_metrics, train_time, cfg)
    
    print("\n" + "="*60)
    print("✓ Deep Learning training complete!")
    print("="*60)

if __name__ == "__main__":
    train_deep_learning()
