"""
Script 05: Hyperparameter Tuning for Deep Learning
Tests different architectures and hyperparameters to find optimal configuration.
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time
from itertools import product
import gc  # Garbage collection for memory management

def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_data(train_path, val_path):
    """Load training and validation data."""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    X_train = train_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
    y_train = train_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    X_val = val_df.drop('Label', axis=1, errors='ignore').select_dtypes(include=[np.number])
    y_val = val_df['Label'].map({'Legitimate': 0, 'Phishing': 1})
    
    return X_train, X_val, y_train, y_val

def scale_features(X_train, X_val):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled

class PhishingDetector(nn.Module):
    """Neural network for phishing detection."""
    
    def __init__(self, input_size, hidden_layers, dropout_rate):
        super(PhishingDetector, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

def create_data_loaders(X_train, X_val, y_train, y_val, batch_size):
    """Create PyTorch DataLoaders."""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val.values).reshape(-1, 1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

def train_and_evaluate(model, train_loader, val_loader, learning_rate, epochs, patience):
    """Train model and return best validation accuracy with memory efficiency."""
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation (memory efficient - no gradient tracking)
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                predicted = (outputs >= 0.5).float()
                correct += (predicted == targets).sum().item()
                total += targets.size(0)
        
        val_acc = correct / total
        avg_val_loss = val_loss / len(val_loader)
        
        # Check for improvement (use loss for better overfitting detection)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                # Early stop detected - model starting to overfit
                break
    
    return best_val_acc, epoch + 1, best_val_loss

def evaluate_final_metrics(model, X_val, y_val):
    """Get final metrics for best model."""
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_pred_proba = model(X_val_tensor).numpy()
        y_val_pred = (y_val_pred_proba >= 0.5).astype(int).flatten()
    
    metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred),
        'recall': recall_score(y_val, y_val_pred),
        'f1': f1_score(y_val, y_val_pred)
    }
    
    return metrics

def tune_hyperparameters():
    """Main hyperparameter tuning function."""
    print("="*70)
    print("DEEP LEARNING HYPERPARAMETER TUNING")
    print("="*70)
    
    print("\n📊 MEMORY & PROCESSOR OPTIMIZATIONS:")
    print("  ✓ Batch processing with DataLoader")
    print("  ✓ torch.no_grad() for validation (no gradient storage)")
    print("  ✓ Automatic memory cleanup after each config")
    print("  ✓ Incremental progress saving (every 10 configs)")
    print("  ✓ Early stopping (patience=5) to avoid wasted computation")
    print("  ✓ Validation loss monitoring for overfitting detection")
    
    # Load config and data
    config = load_config()
    cfg = config['train_deep_learning']
    set_seed(cfg['random_state'])
    
    print("\nLoading data...")
    X_train, X_val, y_train, y_val = load_data(cfg['input_train'], cfg['input_val'])
    X_train_scaled, X_val_scaled = scale_features(X_train, X_val)
    
    input_size = X_train.shape[1]
    print(f"✓ Data loaded: {len(X_train):,} train, {len(X_val):,} val samples")
    print(f"  Input features: {input_size}")
    
    # Define hyperparameter search space
    print("\n" + "="*70)
    print("HYPERPARAMETER SEARCH SPACE")
    print("="*70)
    
    architectures = [
        ([64, 32], "Small (64→32)"),
        ([128, 64, 32], "Medium (128→64→32)"),
        ([256, 128, 64], "Large (256→128→64)"),
        ([128, 64], "Wide-Shallow (128→64)"),
        ([64, 32, 16], "Narrow-Deep (64→32→16)")
    ]
    
    learning_rates = [0.0001, 0.001, 0.01]
    dropout_rates = [0.2, 0.3, 0.5]
    batch_sizes = [32, 64, 128]
    
    print(f"\nArchitectures: {len(architectures)}")
    for arch, name in architectures:
        print(f"  - {name}: {arch}")
    
    print(f"\nLearning rates: {learning_rates}")
    print(f"Dropout rates: {dropout_rates}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"\nTotal configurations to test: {len(architectures) * len(learning_rates) * len(dropout_rates) * len(batch_sizes)}")
    
    # Results storage
    results = []
    
    # Output directory (define early so progress saving works)
    output_dir = Path("reports/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Test configurations
    print("\n" + "="*80)
    print("TESTING CONFIGURATIONS")
    print("="*80)
    print(f"{'Config':<5} {'Architecture':<25} {'LR':<8} {'Dropout':<8} {'Batch':<7} {'Val Acc':<9} {'Epochs':<7} {'Time':<9} {'Status'}")
    print("-"*80)
    
    config_num = 0
    total_configs = len(architectures) * len(learning_rates) * len(dropout_rates) * len(batch_sizes)
    
    for (arch, arch_name), lr, dropout, batch_size in product(architectures, learning_rates, dropout_rates, batch_sizes):
        config_num += 1
        
        # Create model
        set_seed(cfg['random_state'])
        model = PhishingDetector(input_size, arch, dropout)
        train_loader, val_loader = create_data_loaders(X_train_scaled, X_val_scaled, y_train, y_val, batch_size)
        
        # Train and evaluate
        start_time = time.time()
        val_acc, epochs_trained, best_val_loss = train_and_evaluate(
            model, train_loader, val_loader, lr, 
            epochs=30, patience=5  # Reduced for tuning speed
        )
        train_time = time.time() - start_time
        
        # Get detailed metrics
        metrics = evaluate_final_metrics(model, X_val_scaled, y_val)
        
        # Store results (comprehensive logging)
        result = {
            'config_num': config_num,
            'architecture': str(arch),
            'architecture_name': arch_name,
            'learning_rate': lr,
            'dropout_rate': dropout,
            'batch_size': batch_size,
            'val_accuracy': val_acc,
            'val_loss': best_val_loss,
            'val_precision': metrics['precision'],
            'val_recall': metrics['recall'],
            'val_f1': metrics['f1'],
            'epochs_trained': epochs_trained,
            'train_time': train_time,
            'early_stopped': epochs_trained < 30  # Flag if early stopping triggered
        }
        results.append(result)
        
        # Print progress
        stop_indicator = "⚠" if epochs_trained < 30 else "✓"
        print(f"{config_num:<5} {arch_name:<25} {lr:<8.4f} {dropout:<8.2f} {batch_size:<7} {val_acc:<9.4f} {epochs_trained:<7} {train_time:>6.2f}s {stop_indicator}")
        
        # Clear memory after each model (processor/memory efficient)
        del model, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Save progress incrementally every 10 configs (so we don't lose work if interrupted)
        if config_num % 10 == 0:
            temp_df = pd.DataFrame(results)
            temp_path = output_dir / "hyperparameter_tuning_progress.csv"
            temp_df.to_csv(temp_path, index=False)
            print(f"  [Progress saved: {config_num}/{total_configs} configs complete]")
    
    # Convert to DataFrame and save
    results_df = pd.DataFrame(results)
    
    # Delete progress file if it exists
    temp_path = output_dir / "hyperparameter_tuning_progress.csv"
    if temp_path.exists():
        temp_path.unlink()
    
    # Sort by validation accuracy
    results_df = results_df.sort_values('val_accuracy', ascending=False)
    
    csv_path = output_dir / "hyperparameter_tuning_results.csv"
    results_df.to_csv(csv_path, index=False)
    
    # Print summary
    print("\n" + "="*70)
    print("TOP 10 CONFIGURATIONS")
    print("="*70)
    print(f"\n{'Rank':<5} {'Architecture':<25} {'LR':<8} {'Dropout':<8} {'Batch':<7} {'Val Acc':<9} {'F1':<9}")
    print("-"*70)
    
    for idx, row in results_df.head(10).iterrows():
        print(f"{row['config_num']:<5} {row['architecture_name']:<25} {row['learning_rate']:<8.4f} {row['dropout_rate']:<8.2f} {row['batch_size']:<7} {row['val_accuracy']:<9.4f} {row['val_f1']:<9.4f}")
    
    # Best configuration
    best = results_df.iloc[0]
    print("\n" + "="*70)
    print("BEST CONFIGURATION")
    print("="*70)
    print(f"Architecture: {best['architecture_name']}")
    print(f"  Layers: {best['architecture']}")
    print(f"Learning Rate: {best['learning_rate']}")
    print(f"Dropout Rate: {best['dropout_rate']}")
    print(f"Batch Size: {best['batch_size']}")
    print(f"\nPerformance:")
    print(f"  Validation Accuracy: {best['val_accuracy']:.4f}")
    print(f"  Validation Loss: {best['val_loss']:.6f}")
    print(f"  Precision: {best['val_precision']:.4f}")
    print(f"  Recall: {best['val_recall']:.4f}")
    print(f"  F1 Score: {best['val_f1']:.4f}")
    print(f"  Epochs: {best['epochs_trained']}")
    print(f"  Early Stopped: {'Yes (avoided overfitting)' if best['early_stopped'] else 'No'}")
    print(f"  Training Time: {best['train_time']:.2f}s")
    
    # Overfitting analysis
    print("\n" + "="*70)
    print("OVERFITTING ANALYSIS")
    print("="*70)
    early_stopped_count = results_df['early_stopped'].sum()
    print(f"Configurations with early stopping: {early_stopped_count}/{len(results_df)} ({early_stopped_count/len(results_df)*100:.1f}%)")
    print(f"Average epochs (early stopped): {results_df[results_df['early_stopped']]['epochs_trained'].mean():.1f}")
    print(f"Average epochs (ran to completion): {results_df[~results_df['early_stopped']]['epochs_trained'].mean():.1f}")
    
    # Which dropout rates prevented overfitting best
    print("\nDropout effectiveness (% early stopped):")
    for dropout in sorted(results_df['dropout_rate'].unique()):
        dropout_df = results_df[results_df['dropout_rate'] == dropout]
        early_pct = dropout_df['early_stopped'].sum() / len(dropout_df) * 100
        print(f"  {dropout}: {early_pct:.1f}% early stopped")
    
    # Architecture complexity vs overfitting
    print("\nArchitecture complexity vs overfitting:")
    for arch_name in results_df['architecture_name'].unique():
        arch_df = results_df[results_df['architecture_name'] == arch_name]
        early_pct = arch_df['early_stopped'].sum() / len(arch_df) * 100
        avg_epochs = arch_df['epochs_trained'].mean()
        print(f"  {arch_name}: {early_pct:.1f}% early stopped, avg {avg_epochs:.1f} epochs")
    
    # Save best config to JSON
    best_config = {
        'architecture': eval(best['architecture']),
        'learning_rate': float(best['learning_rate']),
        'dropout_rate': float(best['dropout_rate']),
        'batch_size': int(best['batch_size']),
        'performance': {
            'accuracy': float(best['val_accuracy']),
            'precision': float(best['val_precision']),
            'recall': float(best['val_recall']),
            'f1': float(best['val_f1'])
        }
    }
    
    json_path = output_dir / "best_hyperparameters.json"
    with open(json_path, 'w') as f:
        json.dump(best_config, f, indent=2)
    
    print(f"\n✓ Results saved:")
    print(f"  - Full results: {csv_path}")
    print(f"  - Best config: {json_path}")
    
    print("\n" + "="*70)
    print("✓ Hyperparameter tuning complete!")
    print("="*70)

if __name__ == "__main__":
    tune_hyperparameters()
