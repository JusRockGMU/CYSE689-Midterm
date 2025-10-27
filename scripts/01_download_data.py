"""
Script 01: Download StealthPhisher Dataset
Downloads the phishing detection dataset from Mendeley Data repository.
"""

import os
import sys
import yaml
import webbrowser
import pandas as pd
from pathlib import Path
import time

# Load configuration
def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

# Load config
config = load_config()

# Dataset information from config
DATASET_URL = config['download_data']['dataset_url']
OUTPUT_DIR = Path(config['download_data']['output_dir'])
OUTPUT_FILE = OUTPUT_DIR / config['download_data']['output_filename']
EXPECTED_RECORDS = config['download_data']['expected_total_records']

def download_dataset():
    """Guide user through manual dataset download."""
    print("="*60)
    print("StealthPhisher Dataset Download")
    print("="*60)
    
    # Create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check if file already exists
    if OUTPUT_FILE.exists():
        print(f"\n✓ Dataset already exists at: {OUTPUT_FILE}")
        verify_dataset()
        return
    
    print("\n📥 Manual Download Required")
    print("-" * 60)
    print("\nThe StealthPhisher dataset requires manual download from Mendeley Data.")
    print("\nI will open the dataset page in your browser in 3 seconds...")
    print("Please follow these steps:\n")
    
    print("STEP 1: Download the Dataset")
    print("  - The Mendeley Data page will open in your browser")
    print("  - Look for the 'Download' button or 'Files' section")
    print("  - Download the CSV file (should be named something like")
    print("    'stealthphisher_dataset.csv' or 'phishing_dataset.csv')")
    print()
    
    print("STEP 2: Save the Dataset")
    print(f"  - Save or move the downloaded CSV file to:")
    print(f"    {OUTPUT_DIR.absolute()}/")
    print(f"  - Any CSV filename is acceptable (e.g., stealthphisher_dataset.csv)")
    print()
    
    print("STEP 3: Return Here")
    print("  - Once the file is saved in the correct location,")
    print("    return to this terminal and press Enter to verify")
    print()
    
    # Wait and open browser
    time.sleep(3)
    mendeley_url = "https://data.mendeley.com/datasets/m2479kmybx/1"
    print(f"\nOpening browser to: {mendeley_url}")
    webbrowser.open(mendeley_url)
    
    # Wait for user to download
    print("\n" + "="*60)
    input("Press Enter when you have saved the file to the location above...")
    
    # Check for CSV files in the raw directory
    csv_files = list(OUTPUT_DIR.glob("*.csv"))
    
    if not csv_files:
        print(f"\n✗ Error: No CSV files found in {OUTPUT_DIR.absolute()}")
        print("\nPlease ensure you have:")
        print(f"  1. Downloaded the dataset CSV file")
        print(f"  2. Saved it to: {OUTPUT_DIR.absolute()}/")
        print(f"\nThen run 'make data' again.")
        sys.exit(1)
    
    # Use the first CSV file found
    found_file = csv_files[0]
    
    # Rename to expected filename if different
    if found_file != OUTPUT_FILE:
        print(f"\n📝 Found CSV file: {found_file.name}")
        print(f"   Renaming to: {OUTPUT_FILE.name}")
        found_file.rename(OUTPUT_FILE)
    
    print(f"\n✓ Dataset file ready at: {OUTPUT_FILE.absolute()}")
    
    # Verify the downloaded dataset
    verify_dataset()

def verify_dataset():
    """Verify the downloaded dataset and display basic information."""
    print(f"\n{'='*60}")
    print("Dataset Verification")
    print("="*60)
    
    try:
        # Load the dataset
        print(f"\nLoading dataset from: {OUTPUT_FILE}")
        df = pd.read_csv(OUTPUT_FILE)
        
        # Display basic information
        print(f"\n✓ Dataset loaded successfully!")
        print(f"\nDataset Statistics:")
        print(f"  - Total records: {len(df):,}")
        print(f"  - Columns: {list(df.columns)}")
        print(f"  - Column count: {len(df.columns)}")
        
        # Check for label column (common names: label, class, target, is_phishing, etc.)
        label_cols = [col for col in df.columns if col.lower() in ['label', 'class', 'target', 'is_phishing', 'type']]
        
        if label_cols:
            label_col = label_cols[0]
            print(f"\nClass Distribution (Column: '{label_col}'):")
            class_counts = df[label_col].value_counts()
            for label, count in class_counts.items():
                print(f"  - {label}: {count:,} ({count/len(df)*100:.2f}%)")
        
        # Display first few rows
        print(f"\nFirst 3 rows:")
        print(df.head(3).to_string())
        
        print(f"\n{'='*60}")
        print("✓ Dataset verification complete!")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Error verifying dataset: {e}")
        raise

if __name__ == "__main__":
    download_dataset()
