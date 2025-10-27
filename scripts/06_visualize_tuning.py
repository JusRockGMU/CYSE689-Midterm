"""
Script 06: Visualize Hyperparameter Tuning Results
Creates visualizations showing the impact of different hyperparameters.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

def load_tuning_results():
    """Load hyperparameter tuning results."""
    results_path = Path("reports/metrics/hyperparameter_tuning_results.csv")
    return pd.read_csv(results_path)

def plot_architecture_comparison(df):
    """Compare different architectures."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Architecture Comparison', fontsize=16, fontweight='bold')
    
    # Group by architecture
    arch_stats = df.groupby('architecture_name').agg({
        'val_accuracy': ['mean', 'std', 'max'],
        'train_time': 'mean'
    }).round(4)
    
    # Accuracy comparison
    ax = axes[0, 0]
    arch_means = arch_stats[('val_accuracy', 'mean')]
    arch_stds = arch_stats[('val_accuracy', 'std')]
    bars = ax.barh(arch_means.index, arch_means.values, xerr=arch_stds.values, color='skyblue')
    ax.set_xlabel('Validation Accuracy', fontsize=11)
    ax.set_title('Average Accuracy by Architecture', fontsize=12, fontweight='bold')
    ax.set_xlim(arch_means.min() - 0.001, arch_means.max() + 0.001)
    
    # Add value labels
    for bar, val in zip(bars, arch_means.values):
        ax.text(val, bar.get_y() + bar.get_height()/2, f'{val:.4f}',
               ha='left', va='center', fontsize=9)
    
    # Best accuracy per architecture
    ax = axes[0, 1]
    arch_max = arch_stats[('val_accuracy', 'max')]
    bars = ax.barh(arch_max.index, arch_max.values, color='lightgreen')
    ax.set_xlabel('Best Validation Accuracy', fontsize=11)
    ax.set_title('Best Accuracy by Architecture', fontsize=12, fontweight='bold')
    ax.set_xlim(arch_max.min() - 0.001, arch_max.max() + 0.001)
    
    for bar, val in zip(bars, arch_max.values):
        ax.text(val, bar.get_y() + bar.get_height()/2, f'{val:.4f}',
               ha='left', va='center', fontsize=9)
    
    # Training time comparison
    ax = axes[1, 0]
    arch_time = arch_stats[('train_time', 'mean')]
    bars = ax.barh(arch_time.index, arch_time.values, color='salmon')
    ax.set_xlabel('Average Training Time (seconds)', fontsize=11)
    ax.set_title('Training Time by Architecture', fontsize=12, fontweight='bold')
    
    for bar, val in zip(bars, arch_time.values):
        ax.text(val, bar.get_y() + bar.get_height()/2, f'{val:.1f}s',
               ha='left', va='center', fontsize=9)
    
    # Accuracy vs Time scatter
    ax = axes[1, 1]
    for arch_name in df['architecture_name'].unique():
        arch_df = df[df['architecture_name'] == arch_name]
        ax.scatter(arch_df['train_time'], arch_df['val_accuracy'], 
                  label=arch_name, alpha=0.6, s=50)
    ax.set_xlabel('Training Time (seconds)', fontsize=11)
    ax.set_ylabel('Validation Accuracy', fontsize=11)
    ax.set_title('Accuracy vs Training Time', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = Path("reports/figures/architecture_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Architecture comparison saved: {output_path}")

def plot_hyperparameter_heatmaps(df):
    """Create heatmaps showing hyperparameter interactions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Hyperparameter Impact on Validation Accuracy', fontsize=16, fontweight='bold')
    
    # Learning Rate vs Dropout
    ax = axes[0, 0]
    pivot = df.pivot_table(values='val_accuracy', index='dropout_rate', columns='learning_rate', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlGnBu', ax=ax, cbar_kws={'label': 'Val Accuracy'})
    ax.set_title('Learning Rate vs Dropout Rate', fontsize=12, fontweight='bold')
    ax.set_xlabel('Learning Rate', fontsize=11)
    ax.set_ylabel('Dropout Rate', fontsize=11)
    
    # Learning Rate vs Batch Size
    ax = axes[0, 1]
    pivot = df.pivot_table(values='val_accuracy', index='batch_size', columns='learning_rate', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlGnBu', ax=ax, cbar_kws={'label': 'Val Accuracy'})
    ax.set_title('Learning Rate vs Batch Size', fontsize=12, fontweight='bold')
    ax.set_xlabel('Learning Rate', fontsize=11)
    ax.set_ylabel('Batch Size', fontsize=11)
    
    # Dropout vs Batch Size
    ax = axes[1, 0]
    pivot = df.pivot_table(values='val_accuracy', index='batch_size', columns='dropout_rate', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlGnBu', ax=ax, cbar_kws={'label': 'Val Accuracy'})
    ax.set_title('Dropout Rate vs Batch Size', fontsize=12, fontweight='bold')
    ax.set_xlabel('Dropout Rate', fontsize=11)
    ax.set_ylabel('Batch Size', fontsize=11)
    
    # Training time heatmap
    ax = axes[1, 1]
    pivot = df.pivot_table(values='train_time', index='batch_size', columns='learning_rate', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Time (s)'})
    ax.set_title('Training Time: LR vs Batch Size', fontsize=12, fontweight='bold')
    ax.set_xlabel('Learning Rate', fontsize=11)
    ax.set_ylabel('Batch Size', fontsize=11)
    
    plt.tight_layout()
    output_path = Path("reports/figures/hyperparameter_heatmaps.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Hyperparameter heatmaps saved: {output_path}")

def plot_individual_effects(df):
    """Plot individual hyperparameter effects."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Individual Hyperparameter Effects', fontsize=16, fontweight='bold')
    
    # Learning rate effect
    ax = axes[0, 0]
    lr_stats = df.groupby('learning_rate')['val_accuracy'].agg(['mean', 'std', 'count'])
    ax.errorbar(lr_stats.index, lr_stats['mean'], yerr=lr_stats['std'], 
               marker='o', linewidth=2, markersize=8, capsize=5)
    ax.set_xlabel('Learning Rate', fontsize=11)
    ax.set_ylabel('Validation Accuracy', fontsize=11)
    ax.set_title('Learning Rate Effect', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # Dropout effect
    ax = axes[0, 1]
    dropout_stats = df.groupby('dropout_rate')['val_accuracy'].agg(['mean', 'std', 'count'])
    ax.errorbar(dropout_stats.index, dropout_stats['mean'], yerr=dropout_stats['std'],
               marker='s', linewidth=2, markersize=8, capsize=5, color='green')
    ax.set_xlabel('Dropout Rate', fontsize=11)
    ax.set_ylabel('Validation Accuracy', fontsize=11)
    ax.set_title('Dropout Rate Effect', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Batch size effect
    ax = axes[1, 0]
    batch_stats = df.groupby('batch_size')['val_accuracy'].agg(['mean', 'std', 'count'])
    ax.errorbar(batch_stats.index, batch_stats['mean'], yerr=batch_stats['std'],
               marker='^', linewidth=2, markersize=8, capsize=5, color='red')
    ax.set_xlabel('Batch Size', fontsize=11)
    ax.set_ylabel('Validation Accuracy', fontsize=11)
    ax.set_title('Batch Size Effect', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Epochs distribution
    ax = axes[1, 1]
    df['epochs_trained'].hist(bins=15, ax=ax, color='purple', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Epochs Trained (before early stopping)', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title('Early Stopping Distribution', fontsize=12, fontweight='bold')
    ax.axvline(df['epochs_trained'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["epochs_trained"].mean():.1f}')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = Path("reports/figures/hyperparameter_effects.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Hyperparameter effects saved: {output_path}")

def generate_summary_report(df):
    """Generate text summary of tuning results."""
    lines = []
    lines.append("="*70)
    lines.append("HYPERPARAMETER TUNING ANALYSIS")
    lines.append("="*70)
    lines.append("")
    
    # Overall statistics
    lines.append("OVERALL STATISTICS:")
    lines.append("-"*70)
    lines.append(f"Total configurations tested: {len(df)}")
    lines.append(f"Best validation accuracy: {df['val_accuracy'].max():.4f}")
    lines.append(f"Worst validation accuracy: {df['val_accuracy'].min():.4f}")
    lines.append(f"Mean validation accuracy: {df['val_accuracy'].mean():.4f} (±{df['val_accuracy'].std():.4f})")
    lines.append(f"Accuracy range: {(df['val_accuracy'].max() - df['val_accuracy'].min()):.4f}")
    lines.append("")
    
    # Best performers
    lines.append("TOP 5 CONFIGURATIONS:")
    lines.append("-"*70)
    for idx, (_, row) in enumerate(df.head(5).iterrows(), 1):
        lines.append(f"\n{idx}. {row['architecture_name']}")
        lines.append(f"   LR={row['learning_rate']}, Dropout={row['dropout_rate']}, Batch={row['batch_size']}")
        lines.append(f"   Accuracy: {row['val_accuracy']:.4f}, F1: {row['val_f1']:.4f}")
        lines.append(f"   Time: {row['train_time']:.2f}s, Epochs: {row['epochs_trained']}")
    
    lines.append("")
    lines.append("")
    
    # Hyperparameter insights
    lines.append("HYPERPARAMETER INSIGHTS:")
    lines.append("-"*70)
    
    # Learning rate
    lr_best = df.groupby('learning_rate')['val_accuracy'].mean().idxmax()
    lines.append(f"\nLearning Rate:")
    lines.append(f"  Best average: {lr_best}")
    for lr in sorted(df['learning_rate'].unique()):
        mean_acc = df[df['learning_rate'] == lr]['val_accuracy'].mean()
        lines.append(f"    {lr}: {mean_acc:.4f}")
    
    # Dropout
    dropout_best = df.groupby('dropout_rate')['val_accuracy'].mean().idxmax()
    lines.append(f"\nDropout Rate:")
    lines.append(f"  Best average: {dropout_best}")
    for dropout in sorted(df['dropout_rate'].unique()):
        mean_acc = df[df['dropout_rate'] == dropout]['val_accuracy'].mean()
        lines.append(f"    {dropout}: {mean_acc:.4f}")
    
    # Batch size
    batch_best = df.groupby('batch_size')['val_accuracy'].mean().idxmax()
    lines.append(f"\nBatch Size:")
    lines.append(f"  Best average: {batch_best}")
    for batch in sorted(df['batch_size'].unique()):
        mean_acc = df[df['batch_size'] == batch]['val_accuracy'].mean()
        lines.append(f"    {batch}: {mean_acc:.4f}")
    
    # Architecture
    lines.append(f"\nArchitecture:")
    arch_means = df.groupby('architecture_name')['val_accuracy'].mean().sort_values(ascending=False)
    for arch, mean_acc in arch_means.items():
        lines.append(f"  {arch}: {mean_acc:.4f}")
    
    lines.append("")
    lines.append("="*70)
    
    # Save report
    report_text = "\n".join(lines)
    report_path = Path("reports/hyperparameter_tuning_summary.txt")
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n{report_text}")
    print(f"\n✓ Summary report saved: {report_path}")

def main():
    """Main visualization function."""
    print("="*60)
    print("Hyperparameter Tuning Visualization")
    print("="*60)
    
    # Load results
    print("\nLoading tuning results...")
    df = load_tuning_results()
    print(f"✓ Loaded {len(df)} configurations")
    
    # Create output directory
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_architecture_comparison(df)
    plot_hyperparameter_heatmaps(df)
    plot_individual_effects(df)
    
    # Generate summary
    generate_summary_report(df)
    
    print("\n" + "="*60)
    print("✓ Visualization complete!")
    print("="*60)

if __name__ == "__main__":
    main()
