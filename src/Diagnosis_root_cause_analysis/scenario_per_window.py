"""
export_scenarios.py

Scenario per window export. For each dataset, apply the calibrated
scenario rules to every window in a given split and write one row
per window: window_id, timestamp, segment, scenario, sensors.

Does not use model outputs. Reads only:
  {split_dir}/{prefix}/{prefix}_{part}.csv
  {split_dir}/{prefix}/{prefix}_features.json
  {out_dir}/{prefix}/{prefix}_scenario_params.json

Writes:
  {out_dir}/{prefix}/{prefix}_scenarios_{part}.csv
"""
import csv
import logging
from pathlib import Path

from schemas import SOPQuery

logger = logging.getLogger(__name__)


def adapt_file(csv_path: Path, dataset_id: str) -> list[SOPQuery]:
    """
    Reads the diagnosis CSV file and converts each row into a SOPQuery object.
    
    Args:
        csv_path (Path): Path to the {dataset}_diagnosis.csv file.
        dataset_id (str): The name of the dataset (e.g., 'metro', 'pump', 'iot').
        
    Returns:
        list[SOPQuery]: A list of parsed queries ready for the resolver.
    """
    queries = []
    
    if not csv_path.exists():
        logger.error(f"Diagnosis file not found at: {csv_path}")
        return queries

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_index, row in enumerate(reader):
            try:
                # SOPQuery.from_record handles the mapping of prediction, scenario, 
                # timestamps, and culprit sensors from the CSV columns.
                query = SOPQuery.from_record(
                    record=row, 
                    dataset_id=dataset_id, 
                    row_index=row_index
                )
                queries.append(query)
            except Exception as exc:
                logger.warning(f"Skipping row {row_index} due to parsing error: {exc}")
                continue
                
    logger.info(f"Successfully adapted {len(queries)} records from {csv_path.name}")
    return queries