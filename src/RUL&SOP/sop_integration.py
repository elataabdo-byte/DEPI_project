import csv
import json
import logging
from pathlib import Path

from adapter import adapt_file
from sop_resolver import Resolver

logger = logging.getLogger(__name__)


def run_sop_integration(config_path: str) -> Path:
    """
    Orchestrates the SOP integration process.
    
    Reads the diagnosis data and scenarios from Stage 3, resolves the appropriate 
    SOP using the knowledge base, and saves the results to the output directory.
    
    Args:
        config_path (str): Path to the dataset JSON configuration file.
        
    Returns:
        Path: The path to the output directory containing the results.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    
    input_dir = work_dir / "11_diagnosis"
    output_dir = work_dir / "14_sop"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{dataset_name.upper()}] Starting SOP integration...")

    diagnosis_csv_path = input_dir / f"{dataset_name}_diagnosis.csv"
    scenario_csv_path = work_dir / "10_scenarios" / f"{dataset_name}_scenarios_test.csv"
    
    if not diagnosis_csv_path.exists():
        logger.warning(f"[{dataset_name.upper()}] Diagnosis file not found: {diagnosis_csv_path}. Skipping SOP.")
        return output_dir

    # 1. Read and adapt both the diagnosis and scenario CSV files
    queries = adapt_file(diagnosis_csv_path, scenario_csv_path, dataset_id=dataset_name)
    
    if not queries:
        logger.warning(f"[{dataset_name.upper()}] No valid queries found in {diagnosis_csv_path.name}.")
        return output_dir

    # 2. Load the Resolver using the knowledge base directory
    kb_dir = Path(__file__).resolve().parent / "knowledge_base" / "knowledge_base"
    
    try: 
        resolver = Resolver(kb_dir)
    except Exception as exc:
        logger.error(f"[{dataset_name.upper()}] Failed to load Knowledge Base: {exc}")
        return output_dir

    # 3. Resolve each query
    results = []
    for query in queries:
        try:
            decision = resolver.resolve(query)
            
            # Convert SOPResult to dict and append additional decision metadata
            row = decision.result.to_dict()
            row["reason"] = decision.reason
            row["next_action"] = decision.next_action
            row["primary_sensor"] = decision.primary_sensor
            row["sensor_type"] = decision.sensor_type
            
            results.append(row)
        except Exception as exc:
            logger.error(f"Error resolving window {query.window_id}: {exc}")
            continue

    if not results:
        logger.warning(f"[{dataset_name.upper()}] No results generated.")
        return output_dir

    # 4. Save to JSON
    out_json = output_dir / f"{dataset_name}_sop_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 5. Save to CSV
    out_csv = output_dir / f"{dataset_name}_sop_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        
        for row in results:
            # Serialize lists/dicts to JSON strings for CSV compatibility
            serialized_row = {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, tuple)) else v)
                for k, v in row.items()
            }
            writer.writerow(serialized_row)

    # 6. Log Summary
    found_count = sum(1 for r in results if r["status"] == "sop_found")
    total = len(results)
    logger.info(
        f"[{dataset_name.upper()}] SOP Integration completed. "
        f"Resolved {found_count} SOPs out of {total} anomalies. "
        f"Saved to {output_dir}"
    )

    return output_dir


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s | %(levelname)-8s | %(message)s"
    )
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_sop_integration(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] SOP integration failed: {exc}")