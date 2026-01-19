#!/usr/bin/env python3
"""Run benchmark evaluation of all models on GDSC2 data and save results locally."""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tabpfn_gdsc_benchmark.data.loader import GDSCDataLoader
from tabpfn_gdsc_benchmark.data.preprocessor import GDSCPreprocessor
from tabpfn_gdsc_benchmark.models.random_forest import RandomForestModel
from tabpfn_gdsc_benchmark.models.xgboost_model import XGBoostModel
from tabpfn_gdsc_benchmark.models.lightgbm_model import LightGBMModel
from tabpfn_gdsc_benchmark.models.tabpfn_model import TabPFNModel
from tabpfn_gdsc_benchmark.evaluation.cross_validation import cross_validate

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Model configurations
MODEL_CLASSES = {
    "RandomForest": RandomForestModel,
    "XGBoost": XGBoostModel,
    "LightGBM": LightGBMModel,
    "TabPFN": TabPFNModel,
}


def get_top_drugs(preprocessor: GDSCPreprocessor, n_drugs: int = 5) -> list[str]:
    """Get the top N drugs by sample count.
    
    Args:
        preprocessor: Initialized GDSCPreprocessor.
        n_drugs: Number of top drugs to return.
        
    Returns:
        List of drug names.
    """
    summary = preprocessor.get_drug_summary()
    drug_col = summary.columns[0]  # First column is drug name
    return summary[drug_col].head(n_drugs).tolist()


def run_benchmark(
    data_dir: Path,
    output_dir: Path,
    drugs: list[str] | None = None,
    n_drugs: int = 5,
    n_folds: int = 5,
    models: list[str] | None = None,
    task: str = "classification",
    binarization: str = "median",
) -> dict:
    """Run benchmark evaluation on specified drugs and models.
    
    Args:
        data_dir: Path to raw data directory.
        output_dir: Path to save results.
        drugs: List of drug names to evaluate. If None, uses top N drugs.
        n_drugs: Number of top drugs to use if drugs is None.
        n_folds: Number of cross-validation folds.
        models: List of model names to evaluate. If None, uses all models.
        task: Either 'classification' or 'regression'.
        binarization: Binarization method for classification ('median' or 'quartile').
        
    Returns:
        Dictionary containing all results.
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {data_dir}")
    loader = GDSCDataLoader(data_dir)
    data = loader.load_all()
    
    # Initialize preprocessor
    preprocessor = GDSCPreprocessor(data)
    preprocessor.merge_datasets()
    
    # Get drugs to evaluate
    if drugs is None:
        drugs = get_top_drugs(preprocessor, n_drugs)
    logger.info(f"Evaluating drugs: {drugs}")
    
    # Get models to evaluate
    if models is None:
        models = list(MODEL_CLASSES.keys())
    logger.info(f"Evaluating models: {models}")
    
    # Store all results
    all_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "task": task,
            "binarization": binarization,
            "n_folds": n_folds,
            "drugs": drugs,
            "models": models,
        },
        "results": {},
    }
    
    # Results summary for DataFrame
    summary_rows = []
    
    # Run evaluation for each drug
    for drug_name in drugs:
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating drug: {drug_name}")
        logger.info(f"{'='*60}")
        
        try:
            # Prepare data for this drug
            X, y = preprocessor.prepare_ml_data(
                drug_name=drug_name,
                task=task,
                binarization=binarization,
            )
            
            logger.info(f"Data shape: X={X.shape}, y={y.shape}")
            logger.info(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")
            
            all_results["results"][drug_name] = {
                "n_samples": len(y),
                "n_features": X.shape[1],
                "class_distribution": pd.Series(y).value_counts().to_dict(),
                "models": {},
            }
            
            # Run each model
            for model_name in models:
                logger.info(f"\nRunning {model_name}...")
                
                try:
                    model_class = MODEL_CLASSES[model_name]
                    
                    # Run cross-validation
                    cv_results = cross_validate(
                        model_class=model_class,
                        X=X,
                        y=y,
                        n_folds=n_folds,
                        task=task,
                        return_predictions=True,
                    )
                    
                    # Store results
                    all_results["results"][drug_name]["models"][model_name] = {
                        "mean_metrics": cv_results.mean_metrics,
                        "std_metrics": cv_results.std_metrics,
                        "fold_metrics": cv_results.fold_metrics,
                    }
                    
                    # Add to summary
                    for metric_name, mean_value in cv_results.mean_metrics.items():
                        std_value = cv_results.std_metrics.get(metric_name, 0.0)
                        summary_rows.append({
                            "drug": drug_name,
                            "model": model_name,
                            "metric": metric_name,
                            "mean": mean_value,
                            "std": std_value,
                        })
                    
                    logger.info(f"{model_name} results: {cv_results.mean_metrics}")
                    
                except Exception as e:
                    logger.error(f"Error running {model_name} on {drug_name}: {e}")
                    all_results["results"][drug_name]["models"][model_name] = {
                        "error": str(e)
                    }
                    
        except Exception as e:
            logger.error(f"Error preparing data for {drug_name}: {e}")
            all_results["results"][drug_name] = {"error": str(e)}
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save full results as JSON
    json_path = output_dir / f"benchmark_results_{timestamp}.json"
    with open(json_path, "w") as f:
        # Convert numpy types to Python types for JSON serialization
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    logger.info(f"Saved full results to {json_path}")
    
    # Save summary as CSV
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        csv_path = output_dir / f"benchmark_summary_{timestamp}.csv"
        summary_df.to_csv(csv_path, index=False)
        logger.info(f"Saved summary to {csv_path}")
        
        # Also save a pivot table for easy comparison
        pivot_df = summary_df.pivot_table(
            index=["drug", "model"],
            columns="metric",
            values="mean",
            aggfunc="first",
        ).reset_index()
        pivot_path = output_dir / f"benchmark_comparison_{timestamp}.csv"
        pivot_df.to_csv(pivot_path, index=False)
        logger.info(f"Saved comparison table to {pivot_path}")
        
        # Print summary table
        print("\n" + "="*80)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*80)
        
        # Show key metrics for each drug/model combination
        key_metrics = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]
        for drug in drugs:
            print(f"\n{drug}:")
            print("-" * 60)
            drug_data = summary_df[summary_df["drug"] == drug]
            for model in models:
                model_data = drug_data[drug_data["model"] == model]
                if not model_data.empty:
                    metrics_str = []
                    for metric in key_metrics:
                        metric_row = model_data[model_data["metric"] == metric]
                        if not metric_row.empty:
                            mean_val = metric_row["mean"].values[0]
                            std_val = metric_row["std"].values[0]
                            if not np.isnan(mean_val):
                                metrics_str.append(f"{metric}={mean_val:.3f}±{std_val:.3f}")
                    if metrics_str:
                        print(f"  {model}: {', '.join(metrics_str)}")
    
    return all_results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run benchmark evaluation of ML models on GDSC2 data"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw",
        help="Path to raw data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Path to save results",
    )
    parser.add_argument(
        "--drugs",
        nargs="+",
        default=None,
        help="Specific drug names to evaluate (default: top N by sample count)",
    )
    parser.add_argument(
        "--n-drugs",
        type=int,
        default=3,
        help="Number of top drugs to evaluate if --drugs not specified",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_CLASSES.keys()),
        default=None,
        help="Models to evaluate (default: all)",
    )
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
        help="Task type",
    )
    parser.add_argument(
        "--binarization",
        choices=["median", "quartile"],
        default="median",
        help="Binarization method for classification",
    )
    
    args = parser.parse_args()
    
    logger.info("Starting benchmark evaluation")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    
    results = run_benchmark(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        drugs=args.drugs,
        n_drugs=args.n_drugs,
        n_folds=args.n_folds,
        models=args.models,
        task=args.task,
        binarization=args.binarization,
    )
    
    logger.info("\nBenchmark evaluation complete!")
    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
