# TabPFN GDSC Benchmark

Benchmarking TabPFN (Tabular Prior-Data Fitted Network) against traditional machine learning methods for predicting cancer drug response using the GDSC2 (Genomics of Drug Sensitivity in Cancer) dataset.

## Purpose

Predicting how cancer cells respond to therapeutic drugs is a critical challenge in precision oncology. Accurate drug response prediction enables clinicians to select effective treatments for individual patients while avoiding ineffective therapies and their side effects.

This benchmark addresses the question: **Can TabPFN, a transformer-based model pre-trained on synthetic tabular data, outperform established machine learning methods for cancer drug response prediction?**

TabPFN offers several potential advantages for this domain:
- **Zero-shot learning**: No hyperparameter tuning required, making it practical for clinical settings with limited computational resources
- **Small sample performance**: Designed to excel on datasets with fewer than 1,000 samples, which is common in pharmacogenomics
- **Fast inference**: Predictions in milliseconds, enabling rapid screening of drug-cell line combinations

By systematically comparing TabPFN against XGBoost, LightGBM, and Random Forest on the GDSC2 dataset, this project provides empirical evidence to guide model selection for drug sensitivity prediction tasks.

## Overview

This project compares the performance of:
- **TabPFN**: A transformer-based model pre-trained on synthetic tabular data
- **XGBoost**: Gradient boosting framework
- **LightGBM**: Light Gradient Boosting Machine
- **Random Forest**: Ensemble of decision trees

For predicting drug sensitivity (IC50 values) in cancer cell lines.

## Project Structure

```
tabpfn-gdsc-benchmark/
├── configs/
│   └── config.yaml           # Experiment configuration
├── data/
│   ├── raw/                  # Raw GDSC2 data files
│   └── processed/            # Processed datasets
├── results/                  # Benchmark results and plots
├── scripts/
│   ├── download_data.py      # Data download instructions
│   └── run_benchmark.py      # Main benchmark script
├── src/
│   └── tabpfn_gdsc_benchmark/
│       ├── data/
│       │   ├── loader.py     # Data loading utilities
│       │   └── preprocessor.py # Data preprocessing
│       ├── models/
│       │   ├── base.py       # Base model interface
│       │   ├── random_forest.py
│       │   ├── xgboost_model.py
│       │   ├── lightgbm_model.py
│       │   └── tabpfn_model.py
│       └── evaluation/
│           ├── metrics.py    # Evaluation metrics
│           └── cross_validation.py
├── notebooks/                # Jupyter notebooks for analysis
├── tests/                    # Unit tests
├── pyproject.toml
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/tabpfn-gdsc-benchmark.git
cd tabpfn-gdsc-benchmark

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the package
pip install -e .

# For development
pip install -e ".[dev]"
```

## Data Setup

1. Download the required GDSC2 data files:

```bash
python scripts/download_data.py
```

2. Follow the instructions to download from [cancerrxgene.org](https://www.cancerrxgene.org/downloads/bulk_download):
   - GDSC2_fitted_dose_response_*.csv
   - Cell_Lines_Details.csv
   - screened_compounds_rel_*.csv

3. Place the files in `data/raw/`

## Usage

### Quick Start

```bash
# Run the benchmark with default configuration
python scripts/run_benchmark.py

# Run with custom config
python scripts/run_benchmark.py --config configs/config.yaml
```

### Configuration

Edit `configs/config.yaml` to customize:
- Target drugs for analysis
- Task type (classification/regression)
- Cross-validation settings
- Model hyperparameters

### Python API

```python
from tabpfn_gdsc_benchmark.data import GDSCDataLoader, GDSCPreprocessor
from tabpfn_gdsc_benchmark.models import TabPFNModel, XGBoostModel
from tabpfn_gdsc_benchmark.evaluation import cross_validate

# Load and preprocess data
loader = GDSCDataLoader("data/raw")
preprocessor = GDSCPreprocessor(loader.load_all())

# Prepare data for a specific drug
X, y = preprocessor.prepare_ml_data("Erlotinib")

# Train and evaluate models
tabpfn = TabPFNModel()
results = cross_validate(tabpfn, X, y, n_folds=5)
print(f"TabPFN AUROC: {results['auroc_mean']:.3f} ± {results['auroc_std']:.3f}")
```

## Results

Results are saved to `results/` including:
- `benchmark_results.csv`: Detailed metrics for all models and drugs
- Comparison plots (ROC curves, performance bar charts)

## Key Features

- **Automated preprocessing**: Handles missing data, encoding, and feature selection
- **Fair comparison**: Same train/test splits across all models
- **Comprehensive metrics**: AUROC, AUPRC, F1, accuracy for classification; RMSE, MAE, R², Spearman for regression
- **TabPFN constraints handling**: Automatic subsampling for TabPFN's 1000 sample / 100 feature limits
- **SHAP interpretability**: Feature importance analysis with SHAP values

## Improving TabPFN Performance(TO BE EXTENDED)

If TabPFN underperforms on your drug response prediction tasks, consider the following strategies:


### Data Preparation

- **Class balance**: For classification tasks, consider stratified sampling or adjusting the binarization threshold to avoid severe class imbalance
- **Sample weighting**: If certain cell lines are more clinically relevant, consider oversampling or duplicating them in the training set
- **Missing data handling**: Impute missing values carefully; TabPFN may be sensitive to imputation artifacts

### Ensemble Strategies

- **Increase ensemble size**: Set `n_ensemble` to 32 or higher in the config for more stable predictions (at the cost of inference time)
- **Multi-seed ensembling**: Run TabPFN with different random seeds and average predictions
- **Hybrid ensembles**: Combine TabPFN predictions with gradient boosting models using stacking or weighted averaging

### Task Formulation


### Handling TabPFN Constraints

- **Sample limit (1000)**: For larger datasets, use stratified subsampling that preserves the distribution of sensitive/resistant cell lines
- **Feature limit (100)**: Prioritize features using:
  - Correlation with drug response
  - Known biological relevance (drug targets, biomarkers)
  - Variance filtering as a last resort

### Advanced Techniques

- **Calibration**: Apply Platt scaling or isotonic regression to improve probability calibration
- **Confidence filtering**: Use TabPFN's uncertainty estimates to filter low-confidence predictions
- **Domain adaptation**: consider domain adaptation techniques

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@software{tabpfn_gdsc_benchmark,
  title = {TabPFN GDSC Benchmark},
  year = {2024},
  url = {https://github.com/yourusername/tabpfn-gdsc-benchmark}
}
```

## License

MIT License - see LICENSE file for details.

## References

- [TabPFN Paper](https://arxiv.org/abs/2207.01848)
- [GDSC Database](https://www.cancerrxgene.org/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [LightGBM](https://lightgbm.readthedocs.io/)
