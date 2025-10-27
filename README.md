# Phishing URL Detection using Machine Learning

CYSE 689 Midterm Project - Comparing Logistic Regression, SVM, and Deep Learning approaches for phishing detection.

## Project Overview

This project implements and compares three machine learning approaches for detecting phishing URLs using the StealthPhisher dataset (336,749 URLs):
- **Logistic Regression** - Fast baseline model
- **Support Vector Machine (SVM)** - Kernel-based classifier  
- **Deep Learning** - Neural network with early stopping

## Results Summary

- **All models** reach around 99.6–99.9% on validation across sample sizes (10%, 50%, 100%).
- **Deep Learning (DL)** is the top performer overall and improves slightly with more data.
- **Logistic Regression (LR)** is consistently the fastest and very competitive.
- **SVM** is accurate but becomes much slower as data grows.

See detailed numbers and plots in:
- `reports/metrics/model_comparison.csv`
- `reports/model_comparison_summary.txt`
- `reports/figures/model_comparison_metrics.png`
- `reports/figures/training_time_comparison.png`

## Quick Start

### 1. Setup Environment
```bash
make env                    # Create virtual environment with Python 3.12
source phish-env/bin/activate
```

### 2. Run Full Pipeline
```bash
make pipeline              # Complete pipeline: data → train → compare
```

Or run steps individually:
```bash
make data                  # Download dataset
make preprocess            # Preprocess and analyze features
make train-all             # Train all three models
make compare               # Generate comparison & visualizations
```

### 3. Retrain Models
```bash
make retrain               # Preprocess → train → compare (skip download)
```

## Available Make Commands

### Environment Management
- `make env` - Create virtual environment
- `make deps` - Install/update dependencies
- `make clean-env` - Remove virtual environment

### Data Processing
- `make data` - Download dataset
- `make preprocess` - Preprocess data (sample percent and split configured in `config/config.yaml`)

### Model Training
- `make train-lr` - Train Logistic Regression
- `make train-svm` - Train SVM  
- `make train-dl` - Train Deep Learning
- `make train-all` - Train all three models sequentially

### Analysis
- `make compare` - Generate comparison table & visualizations

### Pipelines
- `make pipeline` - Full pipeline (data → preprocess → train → compare)
- `make retrain` - Retrain pipeline (preprocess → train → compare)

## Key Findings

1. **All models around 99.6–99.9%** on validation
2. **Deep Learning performs best overall** and scales better than SVM
3. **Logistic Regression is fastest** and very competitive
4. **SVM is accurate** but training time grows quickly with data size

## Output Files for Report

### Metrics
- `reports/metrics/model_comparison.csv` - Comparison table
- `reports/metrics/*_metrics.json` - Detailed metrics per model
- `reports/model_comparison_summary.txt` - Text summary

### Visualizations (300 DPI, publication-ready)
- `reports/figures/model_comparison_metrics.png`
- `reports/figures/confusion_matrices.png`
- `reports/figures/dl_learning_curves.png`
- `reports/figures/training_time_comparison.png`

### Feature Analysis
- `reports/metrics/feature_audit_overview.csv`
- `reports/metrics/feature_importance_{lr,svm,dl}.csv`
- `reports/figures/importance_{lr,svm,dl}.png`
- `reports/figures/corr_heatmap_top.png`

## Submission Contents

This submission keeps only what’s needed to review and reproduce results:
- Keep: `Makefile`, `requirements.txt`, `README.md`
- Keep: `config/`, `scripts/`, `reports/`, `report/`
- Keep: `data/processed/` (train/val/test CSVs)
- Removed: local envs (e.g., `phish-env/`), `models/`, `data/raw/`, caches, and extra docs

## Dataset

StealthPhisher dataset on Mendeley Data: https://doi.org/10.17632/m2479kmybx.1
