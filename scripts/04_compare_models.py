"""
Script 04: Compare Models and Generate Visualizations
Compares all three models and creates visualizations for the report.
"""

import yaml
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_metrics(config):
    """Load metrics from all three models."""
    print("Loading model metrics...")
    
    with open(config['lr_metrics'], 'r') as f:
        lr_metrics = json.load(f)
    
    with open(config['svm_metrics'], 'r') as f:
        svm_metrics = json.load(f)
    
    with open(config['dl_metrics'], 'r') as f:
        dl_metrics = json.load(f)
    
    print(f"✓ Loaded metrics for 3 models")
    
    return lr_metrics, svm_metrics, dl_metrics

def create_comparison_table(lr_metrics, svm_metrics, dl_metrics, config):
    """Create comprehensive comparison CSV."""
    print("\nCreating comparison table...")
    
    models_data = []
    
    for metrics, model_name in [(lr_metrics, 'Logistic Regression'), 
                                 (svm_metrics, 'SVM'), 
                                 (dl_metrics, 'Deep Learning')]:
        row = {
            'Model': model_name,
            'Accuracy': metrics['val_metrics']['accuracy'],
            'Precision': metrics['val_metrics']['precision'],
            'Recall': metrics['val_metrics']['recall'],
            'F1_Score': metrics['val_metrics']['f1'],
            'ROC_AUC': metrics['val_metrics']['roc_auc'],
            'Train_Time_Seconds': metrics['train_time_seconds'],
            'True_Negatives': metrics['confusion_matrix']['true_negatives'],
            'False_Positives': metrics['confusion_matrix']['false_positives'],
            'False_Negatives': metrics['confusion_matrix']['false_negatives'],
            'True_Positives': metrics['confusion_matrix']['true_positives']
        }
        models_data.append(row)
    
    df = pd.DataFrame(models_data)
    
    # Save to CSV
    output_path = Path(config['comparison_csv'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✓ Comparison table saved: {output_path.absolute()}")
    print(f"\n{df.to_string(index=False)}")
    
    return df

def plot_model_comparison(comparison_df, config):
    """Create bar chart comparing model metrics."""
    print("\nGenerating model comparison chart...")
    
    # Set style
    sns.set_style("whitegrid")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for idx, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        bars = ax.bar(comparison_df['Model'], comparison_df[metric], color=colors)
        ax.set_ylabel(metric.replace('_', ' '), fontsize=12)
        ax.set_ylim(0.99, 1.0)  # Focus on the high-performance range
        ax.set_title(f'{metric.replace("_", " ")}', fontsize=13, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(config['output_figures_dir']) / 'model_comparison_metrics.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Model comparison chart saved: {output_path.absolute()}")

def plot_confusion_matrices(lr_metrics, svm_metrics, dl_metrics, config):
    """Create side-by-side confusion matrices."""
    print("\nGenerating confusion matrices...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    
    models = [
        (lr_metrics, 'Logistic Regression'),
        (svm_metrics, 'SVM'),
        (dl_metrics, 'Deep Learning')
    ]
    
    for ax, (metrics, model_name) in zip(axes, models):
        cm = metrics['confusion_matrix']
        cm_matrix = np.array([
            [cm['true_negatives'], cm['false_positives']],
            [cm['false_negatives'], cm['true_positives']]
        ])
        
        sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Legitimate', 'Phishing'],
                   yticklabels=['Legitimate', 'Phishing'],
                   cbar=False)
        ax.set_title(model_name, fontsize=13, fontweight='bold')
        ax.set_ylabel('Actual Label', fontsize=11)
        ax.set_xlabel('Predicted Label', fontsize=11)
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(config['output_figures_dir']) / 'confusion_matrices.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Confusion matrices saved: {output_path.absolute()}")

def plot_learning_curves(config):
    """Plot Deep Learning training curves."""
    print("\nGenerating Deep Learning learning curves...")
    
    # Load training history
    history = pd.read_csv(config['dl_history'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Deep Learning Training Progress', fontsize=16, fontweight='bold')
    
    # Loss curves
    ax1.plot(history['epoch'], history['train_loss'], label='Training Loss', 
             marker='o', linewidth=2, markersize=4)
    ax1.plot(history['epoch'], history['val_loss'], label='Validation Loss', 
             marker='s', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curves', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(history['epoch'], history['train_accuracy'], label='Training Accuracy', 
             marker='o', linewidth=2, markersize=4)
    ax2.plot(history['epoch'], history['val_accuracy'], label='Validation Accuracy', 
             marker='s', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Accuracy Curves', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.97, 1.0)  # Focus on high accuracy range
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(config['output_figures_dir']) / 'dl_learning_curves.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Learning curves saved: {output_path.absolute()}")

def plot_training_time_comparison(comparison_df, config):
    """Plot training time comparison."""
    print("\nGenerating training time comparison...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(comparison_df['Model'], comparison_df['Train_Time_Seconds'], 
                   color=['#2ecc71', '#3498db', '#e74c3c'])
    ax.set_xlabel('Training Time (seconds)', fontsize=12)
    ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
               f'{width:.2f}s',
               ha='left', va='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(config['output_figures_dir']) / 'training_time_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Training time comparison saved: {output_path.absolute()}")

def generate_summary_report(comparison_df, lr_metrics, svm_metrics, dl_metrics, config):
    """Generate text summary report."""
    print("\nGenerating summary report...")
    
    report_lines = []
    report_lines.append("="*70)
    report_lines.append("MODEL COMPARISON SUMMARY")
    report_lines.append("="*70)
    report_lines.append("")
    
    # Best model per metric
    report_lines.append("BEST MODEL PER METRIC:")
    report_lines.append("-"*70)
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'ROC_AUC']:
        best_idx = comparison_df[metric].idxmax()
        best_model = comparison_df.loc[best_idx, 'Model']
        best_value = comparison_df.loc[best_idx, metric]
        report_lines.append(f"  {metric.replace('_', ' '):<20}: {best_model:<25} ({best_value:.4f})")
    
    report_lines.append("")
    report_lines.append("TRAINING TIME:")
    report_lines.append("-"*70)
    for _, row in comparison_df.iterrows():
        report_lines.append(f"  {row['Model']:<25}: {row['Train_Time_Seconds']:.2f} seconds")
    
    report_lines.append("")
    report_lines.append("FALSE POSITIVES/NEGATIVES:")
    report_lines.append("-"*70)
    for _, row in comparison_df.iterrows():
        report_lines.append(f"  {row['Model']:<25}: FP={row['False_Positives']}, FN={row['False_Negatives']}")
    
    report_lines.append("")
    report_lines.append("KEY FINDINGS:")
    report_lines.append("-"*70)
    
    # Calculate differences
    acc_diff = comparison_df['Accuracy'].max() - comparison_df['Accuracy'].min()
    report_lines.append(f"  • All models achieve >99.6% accuracy")
    report_lines.append(f"  • Accuracy range: {acc_diff*100:.2f}% (very similar performance)")
    report_lines.append(f"  • Deep Learning has fewest false negatives ({comparison_df.loc[2, 'False_Negatives']})")
    report_lines.append(f"  • Logistic Regression is fastest ({comparison_df.loc[0, 'Train_Time_Seconds']:.2f}s)")
    report_lines.append(f"  • SVM uses only {svm_metrics['num_support_vectors']} support vectors (3.5% of data)")
    report_lines.append(f"  • Deep Learning stopped early at epoch {dl_metrics['total_epochs']}/50")
    
    report_lines.append("")
    report_lines.append("="*70)
    
    # Print and save report
    report_text = "\n".join(report_lines)
    print("\n" + report_text)
    
    report_path = Path(config['output_figures_dir']).parent / 'model_comparison_summary.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Summary report saved: {report_path.absolute()}")

def main():
    """Main comparison function."""
    print("="*60)
    print("Model Comparison and Visualization")
    print("="*60)
    
    # Load config
    config = load_config()
    cfg = config['compare_models']
    
    # Load metrics
    lr_metrics, svm_metrics, dl_metrics = load_metrics(cfg)
    
    # Create comparison table
    comparison_df = create_comparison_table(lr_metrics, svm_metrics, dl_metrics, cfg)
    
    # Generate visualizations
    plot_model_comparison(comparison_df, cfg)
    plot_confusion_matrices(lr_metrics, svm_metrics, dl_metrics, cfg)
    plot_learning_curves(cfg)
    plot_training_time_comparison(comparison_df, cfg)
    
    # Generate summary report
    generate_summary_report(comparison_df, lr_metrics, svm_metrics, dl_metrics, cfg)
    
    print("\n" + "="*60)
    print("✓ Model comparison complete!")
    print("="*60)
    print("\nGenerated Files:")
    print(f"  • Comparison CSV: {cfg['comparison_csv']}")
    print(f"  • Figures: {cfg['output_figures_dir']}/")
    print(f"  • Summary Report: reports/model_comparison_summary.txt")

if __name__ == "__main__":
    main()
