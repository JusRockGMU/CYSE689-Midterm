# Phishing Detection Project
# Environment Management Makefile

# Virtual environment name
VENV_NAME = phish-env
PYTHON = $(VENV_NAME)/bin/python3
PIP = $(VENV_NAME)/bin/pip

# Default target
.DEFAULT_GOAL := help

# Help target to show available commands
.PHONY: help
help:
	@echo "Environment Management Commands:"
	@echo "  make env          Create and set up the virtual environment"
	@echo "  make activate     Show activation command"
	@echo "  make deps         Install/update Python dependencies"
	@echo "  make clean-env    Remove the virtual environment"
	@echo "  make clean        Clean temporary files (__pycache__, *.pyc)"
	@echo "  make clean-all    Clean all generated files (keep raw data)"
	@echo ""
	@echo "Data Commands:"
	@echo "  make data         Download the StealthPhisher dataset"
	@echo "  make preprocess   Preprocess data and generate feature analysis"
	@echo ""
	@echo "Model Training Commands:"
	@echo "  make train-lr     Train Logistic Regression model"
	@echo "  make train-svm    Train SVM model"
	@echo "  make train-dl     Train Deep Learning model"
	@echo "  make train-all    Train all three models sequentially"
	@echo ""
	@echo "Analysis Commands:"
	@echo "  make compare      Compare models and generate visualizations"
	@echo "  make tune         Run hyperparameter tuning for Deep Learning"
	@echo "  make viz-tune     Visualize hyperparameter tuning results"
	@echo "  make feature-audit Run feature leakage and importance audit"
	@echo ""
	@echo "Pipeline Commands:"
	@echo "  make pipeline     Run full pipeline (data → preprocess → train → compare)"
	@echo "  make retrain      Retrain pipeline (preprocess → train → compare)"
	@echo ""
	@echo "Debug Commands:"
	@echo "  make validate-lr  Validate Logistic Regression model"
	@echo "  make validate-svm Validate SVM model"
	@echo ""
	@echo "  make help         Show this help message"

# Create and set up the virtual environment
.PHONY: env
env:
	@echo "Creating virtual environment '$(VENV_NAME)' with Python 3.12..."
	python3.12 -m venv $(VENV_NAME)
	@echo "\nInstalling dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "\n✅ Environment setup complete!"
	@echo "To activate the environment, run:"
	@echo "  source $(VENV_NAME)/bin/activate"

# Show activation command
.PHONY: activate
activate:
	@echo "To activate the virtual environment, run:"
	@echo "  source $(VENV_NAME)/bin/activate"

# Install/update Python dependencies
.PHONY: deps
deps:
	@echo "Installing/updating dependencies..."
	$(PIP) install --upgrade -r requirements.txt
	@echo "\n✅ Dependencies installed/updated"

# Download the StealthPhisher dataset
.PHONY: data
data:
	@echo "Running data download script..."
	$(PYTHON) scripts/01_download_data.py

# Preprocess data and generate feature analysis
.PHONY: preprocess
preprocess:
	@echo "Running preprocessing script..."
	$(PYTHON) scripts/02_preprocess.py

# Train Logistic Regression model
.PHONY: train-lr
train-lr:
	@echo "Training Logistic Regression model..."
	$(PYTHON) scripts/03a_train_logistic_regression.py

# Train SVM model
.PHONY: train-svm
train-svm:
	@echo "Training SVM model..."
	$(PYTHON) scripts/03b_train_svm.py

# Train Deep Learning model
.PHONY: train-dl
train-dl:
	@echo "Training Deep Learning model..."
	$(PYTHON) scripts/03c_train_deep_learning.py

# Train all three models sequentially
.PHONY: train-all
train-all:
	@echo "Training all three models..."
	@echo ""
	@$(MAKE) train-lr
	@echo ""
	@$(MAKE) train-svm
	@echo ""
	@$(MAKE) train-dl
	@echo ""
	@echo "✅ All models trained successfully!"

# Compare models and generate visualizations
.PHONY: compare
compare:
	@echo "Comparing models and generating visualizations..."
	$(PYTHON) scripts/04_compare_models.py

# Run hyperparameter tuning
.PHONY: tune
tune:
	@echo "Running hyperparameter tuning..."
	$(PYTHON) scripts/05_tune_hyperparameters.py

# Visualize hyperparameter tuning results
.PHONY: viz-tune
viz-tune:
	@echo "Visualizing hyperparameter tuning results..."
	$(PYTHON) scripts/06_visualize_tuning.py

# Feature audit: leakage checks and feature influence across models
.PHONY: feature-audit
feature-audit:
	@echo "Running feature leakage and importance audit..."
	$(PYTHON) scripts/07_feature_audit.py

# Full pipeline: data → preprocess → train all → compare
.PHONY: pipeline
pipeline:
	@echo "Running full pipeline..."
	@echo ""
	@$(MAKE) data
	@echo ""
	@$(MAKE) preprocess
	@echo ""
	@$(MAKE) train-all
	@echo ""
	@$(MAKE) compare
	@echo ""
	@echo "✅ Full pipeline complete!"

# Retrain pipeline: preprocess → train all → compare
.PHONY: retrain
retrain:
	@echo "Running retrain pipeline..."
	@echo ""
	@$(MAKE) preprocess
	@echo ""
	@$(MAKE) train-all
	@echo ""
	@$(MAKE) compare
	@echo ""
	@echo "✅ Retrain pipeline complete!"

# Remove virtual environment
.PHONY: clean-env
clean-env:
	@echo "Removing virtual environment '$(VENV_NAME)'..."
	rm -rf $(VENV_NAME)
	@echo "✅ Virtual environment removed"

# Clean temporary files
.PHONY: clean
clean:
	@echo "Cleaning temporary files..."
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.py[co]" -delete
	@echo "✅ Temporary files cleaned"

# Clean all generated data (keep raw data)
.PHONY: clean-all
clean-all:
	@echo "Cleaning all generated files (keeping raw data)..."
	rm -rf data/processed
	rm -rf models/logistic_regression/*.joblib
	rm -rf models/svm/*.joblib
	rm -rf models/dl/*.pth models/dl/*.joblib
	rm -f reports/metrics/*.json
	rm -f reports/metrics/*.csv
	rm -f reports/figures/*.png
	rm -f reports/*.txt
	@echo "✅ All generated files cleaned (raw data preserved)"

# ============================================================================
# DEBUG SECTION - Can be removed after testing/validation is complete
# ============================================================================

# Validate Logistic Regression model
.PHONY: validate-lr
validate-lr:
	@echo "Validating Logistic Regression model..."
	$(PYTHON) scripts/debug/validate_lr.py

# Validate SVM model
.PHONY: validate-svm
validate-svm:
	@echo "Validating SVM model..."
	$(PYTHON) scripts/debug/validate_svm.py

# ============================================================================
# END DEBUG SECTION
# ============================================================================