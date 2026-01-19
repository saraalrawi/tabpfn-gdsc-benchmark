"""Data loader for GDSC2 dataset files."""

import glob
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class GDSCDataLoader:
    """Loader for GDSC2 (Genomics of Drug Sensitivity in Cancer) dataset files.

    This class handles loading of:
    - Drug response data (IC50 values)
    - Cell line annotations (tissue type, cancer type)
    - Compound/drug annotations

    Attributes:
        data_dir: Path to the directory containing raw GDSC data files.
    """

    def __init__(self, data_dir: str | Path) -> None:
        """Initialize the GDSC data loader.

        Args:
            data_dir: Path to directory containing raw GDSC data files.
        """
        self.data_dir = Path(data_dir)
        self._validate_data_dir()

    def _validate_data_dir(self) -> None:
        """Validate that the data directory exists."""
        if not self.data_dir.exists():
            logger.warning(f"Data directory does not exist: {self.data_dir}")
            logger.info("Please run scripts/download_data.py to get the required files.")

    def _find_file(self, pattern: str) -> Optional[Path]:
        """Find a file matching the given pattern in the data directory.

        Args:
            pattern: Glob pattern to match files.

        Returns:
            Path to the matching file, or None if not found.
        """
        matches = list(self.data_dir.glob(pattern))
        if not matches:
            logger.warning(f"No files found matching pattern: {pattern}")
            return None
        if len(matches) > 1:
            logger.warning(f"Multiple files found matching {pattern}, using: {matches[0]}")
        return matches[0]

    def load_drug_response(self) -> pd.DataFrame:
        """Load GDSC2 fitted dose response data.

        The drug response file contains IC50 values for drug-cell line combinations.

        Returns:
            DataFrame with columns including:
            - COSMIC_ID: Cell line identifier
            - DRUG_ID: Drug identifier
            - DRUG_NAME: Drug name
            - LN_IC50: Natural log of IC50 value
            - AUC: Area under the dose-response curve
            - RMSE: Fit quality metric

        Raises:
            FileNotFoundError: If the drug response file is not found.
        """
        file_path = self._find_file("GDSC2_fitted_dose_response*.csv")
        if file_path is None:
            raise FileNotFoundError(
                "Drug response file not found. Expected: GDSC2_fitted_dose_response_*.csv"
            )

        logger.info(f"Loading drug response data from: {file_path}")
        df = pd.read_csv(file_path)

        # Basic validation
        required_cols = ["COSMIC_ID", "DRUG_ID", "DRUG_NAME", "LN_IC50"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Drug response file missing required columns: {missing_cols}")

        logger.info(f"Loaded {len(df)} drug response records")
        logger.info(f"Unique drugs: {df['DRUG_NAME'].nunique()}")
        logger.info(f"Unique cell lines: {df['COSMIC_ID'].nunique()}")

        return df

    def load_cell_lines(self) -> pd.DataFrame:
        """Load cell line annotation data.

        Contains information about cell line tissue of origin and cancer type.

        Returns:
            DataFrame with columns including:
            - COSMIC_ID: Cell line identifier (may be named differently)
            - Site: Tissue site
            - Cancer Type: Cancer type classification

        Raises:
            FileNotFoundError: If the cell lines file is not found.
        """
        file_path = self._find_file("Cell_Lines_Details*.csv")
        if file_path is None:
            raise FileNotFoundError(
                "Cell lines file not found. Expected: Cell_Lines_Details.csv"
            )

        logger.info(f"Loading cell line data from: {file_path}")

        # Try different encodings as GDSC files sometimes have encoding issues
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Could not read {file_path} with any supported encoding")

        # Standardize column names - GDSC files may have different naming conventions
        column_mapping = {
            "COSMIC identifier": "COSMIC_ID",
            "COSMIC_identifier": "COSMIC_ID",
            "Sample Name": "CELL_LINE_NAME",
            "GDSC Tissue descriptor 1": "TISSUE",
            "GDSC Tissue descriptor 2": "TISSUE_SUBTYPE",
            "Cancer Type (matching TCGA label)": "CANCER_TYPE",
            "Cancer Type": "CANCER_TYPE",
        }

        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

        logger.info(f"Loaded {len(df)} cell line records")

        return df

    def load_compounds(self) -> pd.DataFrame:
        """Load compound/drug annotation data.

        Contains information about screened compounds including targets and pathways.

        Returns:
            DataFrame with columns including:
            - DRUG_ID: Drug identifier
            - DRUG_NAME: Drug name
            - TARGET: Drug target
            - TARGET_PATHWAY: Target pathway

        Raises:
            FileNotFoundError: If the compounds file is not found.
        """
        file_path = self._find_file("screened_compounds_rel*.csv")
        if file_path is None:
            raise FileNotFoundError(
                "Compounds file not found. Expected: screened_compounds_rel_*.csv"
            )

        logger.info(f"Loading compound data from: {file_path}")
        df = pd.read_csv(file_path)

        # Standardize column names
        column_mapping = {
            "Drug Id": "DRUG_ID",
            "Drug Name": "DRUG_NAME",
            "Synonyms": "SYNONYMS",
            "Target": "TARGET",
            "Target Pathway": "TARGET_PATHWAY",
            "PubChem": "PUBCHEM_ID",
        }

        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

        logger.info(f"Loaded {len(df)} compound records")

        return df

    def load_all(self) -> dict[str, pd.DataFrame]:
        """Load all GDSC2 data files.

        Returns:
            Dictionary with keys:
            - 'drug_response': Drug response DataFrame
            - 'cell_lines': Cell line annotations DataFrame
            - 'compounds': Compound annotations DataFrame
        """
        logger.info("Loading all GDSC2 data files...")

        data = {}

        try:
            data["drug_response"] = self.load_drug_response()
        except FileNotFoundError as e:
            logger.error(f"Failed to load drug response: {e}")
            raise

        try:
            data["cell_lines"] = self.load_cell_lines()
        except FileNotFoundError as e:
            logger.warning(f"Cell lines file not found: {e}")
            data["cell_lines"] = None

        try:
            data["compounds"] = self.load_compounds()
        except FileNotFoundError as e:
            logger.warning(f"Compounds file not found: {e}")
            data["compounds"] = None

        logger.info("Data loading complete")
        return data

    def get_available_files(self) -> list[str]:
        """List all CSV files available in the data directory.

        Returns:
            List of filenames found in the data directory.
        """
        if not self.data_dir.exists():
            return []
        return [f.name for f in self.data_dir.glob("*.csv")]
