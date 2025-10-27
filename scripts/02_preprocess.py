"""
Script 02: Preprocess Data
Analyzes features, samples data, and splits into train/val/test sets.
"""

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def categorize_features(df, label_col='Label'):
    """Categorize features by type for analysis."""
    features = [col for col in df.columns if col != label_col]
    
    categories = {
        'URL_Features': [],
        'Domain_Features': [],
        'Content_Features': [],
        'Security_Features': [],
        'Complexity_Features': [],
        'Other_Features': []
    }
    
    # Categorize based on feature names
    for feature in features:
        feature_lower = feature.lower()
        
        if any(keyword in feature_lower for keyword in ['url', 'length', 'path', 'query', 'fragment', 'anchor']):
            categories['URL_Features'].append(feature)
        elif any(keyword in feature_lower for keyword in ['domain', 'tld', 'subdomain', 'ip']):
            categories['Domain_Features'].append(feature)
        elif any(keyword in feature_lower for keyword in ['title', 'favicon', 'image', 'css', 'js', 'iframe', 'popup', 'form', 'href']):
            categories['Content_Features'].append(feature)
        elif any(keyword in feature_lower for keyword in ['ssl', 'redirect', 'responsive', 'robots']):
            categories['Security_Features'].append(feature)
        elif any(keyword in feature_lower for keyword in ['complexity', 'entropy', 'fractal', 'kolmogorov', 'pattern']):
            categories['Complexity_Features'].append(feature)
        else:
            categories['Other_Features'].append(feature)
    
    return categories

def generate_feature_report(df, categories, output_path, label_col='Label'):
    """Generate detailed feature analysis report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("FEATURE ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Overall statistics
        f.write(f"Total Features: {len(df.columns) - 1}\n")
        f.write(f"Total Records: {len(df):,}\n")
        f.write(f"Label Column: {label_col}\n\n")
        
        # Class distribution
        f.write("-"*80 + "\n")
        f.write("CLASS DISTRIBUTION\n")
        f.write("-"*80 + "\n")
        class_counts = df[label_col].value_counts()
        for label, count in class_counts.items():
            f.write(f"  {label}: {count:,} ({count/len(df)*100:.2f}%)\n")
        f.write("\n")
        
        # Feature categories
        for category, features in categories.items():
            if not features:
                continue
                
            f.write("="*80 + "\n")
            f.write(f"{category.upper().replace('_', ' ')} ({len(features)} features)\n")
            f.write("="*80 + "\n\n")
            
            for feature in features:
                f.write(f"Feature: {feature}\n")
                f.write(f"  Data Type: {df[feature].dtype}\n")
                f.write(f"  Missing Values: {df[feature].isnull().sum()}\n")
                f.write(f"  Unique Values: {df[feature].nunique()}\n")
                
                if pd.api.types.is_numeric_dtype(df[feature]):
                    f.write(f"  Min: {df[feature].min()}\n")
                    f.write(f"  Max: {df[feature].max()}\n")
                    f.write(f"  Mean: {df[feature].mean():.4f}\n")
                    f.write(f"  Std: {df[feature].std():.4f}\n")
                
                f.write("\n")
    
    print(f"✓ Feature report saved to: {output_path.absolute()}")

def preprocess_data():
    """Main preprocessing function."""
    print("="*60)
    print("Data Preprocessing & Feature Analysis")
    print("="*60)
    
    # Load config
    config = load_config()
    cfg = config['preprocess_data']
    
    # Load data
    print(f"\nLoading data from: {cfg['input_file']}")
    df = pd.read_csv(cfg['input_file'])
    print(f"✓ Loaded {len(df):,} records with {len(df.columns)} columns")
    
    # Analyze features
    print("\n" + "-"*60)
    print("Analyzing Features...")
    print("-"*60)
    
    categories = categorize_features(df)
    for category, features in categories.items():
        if features:
            print(f"  {category.replace('_', ' ')}: {len(features)} features")
    
    # Generate feature report
    print(f"\nGenerating feature analysis report...")
    generate_feature_report(df, categories, cfg['feature_report'])
    
    # Sampling
    if cfg['use_sample']:
        original_size = len(df)
        sample_size = int(original_size * cfg['sample_percent'])
        print(f"\n" + "-"*60)
        print(f"Sampling Data")
        print("-"*60)
        print(f"  Original size: {original_size:,}")
        print(f"  Sample percent: {cfg['sample_percent']*100:.1f}%")
        print(f"  Sample size: {sample_size:,}")
        
        if cfg['stratify']:
            df = df.groupby('Label', group_keys=False).apply(
                lambda x: x.sample(frac=cfg['sample_percent'], random_state=cfg['random_seed'])
            ).reset_index(drop=True)
            print(f"  Stratified sampling: Yes")
        else:
            df = df.sample(n=sample_size, random_state=cfg['random_seed']).reset_index(drop=True)
        
        print(f"✓ Sampled to {len(df):,} records")
        
        # Show class balance after sampling
        class_counts = df['Label'].value_counts()
        for label, count in class_counts.items():
            print(f"    {label}: {count:,} ({count/len(df)*100:.2f}%)")
    else:
        print(f"\n✓ Using full dataset ({len(df):,} records)")
    
    # Split data
    print(f"\n" + "-"*60)
    print("Splitting Data")
    print("-"*60)
    print(f"  Train: {cfg['train_ratio']*100:.0f}%")
    print(f"  Val: {cfg['val_ratio']*100:.0f}%")
    print(f"  Test: {cfg['test_ratio']*100:.0f}%")
    
    # First split: separate test set
    train_val, test = train_test_split(
        df, 
        test_size=cfg['test_ratio'],
        random_state=cfg['random_seed'],
        stratify=df['Label']
    )
    
    # Second split: separate train and val
    val_size = cfg['val_ratio'] / (cfg['train_ratio'] + cfg['val_ratio'])
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        random_state=cfg['random_seed'],
        stratify=train_val['Label']
    )
    
    print(f"\n✓ Split complete:")
    print(f"  Train: {len(train):,} records")
    print(f"  Val: {len(val):,} records")
    print(f"  Test: {len(test):,} records")
    
    # Save splits
    output_dir = Path(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / cfg['output_train']
    val_path = output_dir / cfg['output_val']
    test_path = output_dir / cfg['output_test']
    
    print(f"\n" + "-"*60)
    print("Saving Processed Data")
    print("-"*60)
    
    train.to_csv(train_path, index=False)
    print(f"✓ Train set saved: {train_path.absolute()}")
    
    val.to_csv(val_path, index=False)
    print(f"✓ Val set saved: {val_path.absolute()}")
    
    test.to_csv(test_path, index=False)
    print(f"✓ Test set saved: {test_path.absolute()}")
    
    print("\n" + "="*60)
    print("✓ Preprocessing complete!")
    print("="*60)

if __name__ == "__main__":
    preprocess_data()
