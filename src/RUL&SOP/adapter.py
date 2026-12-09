import csv
import json
import logging
from pathlib import Path

from dataclasses import dataclass
from retriever import load_retriever, retrieve_candidates
from schemas import (
    SOPResult,
    STATUS_MANUAL_REVIEW,
    STATUS_NO_SOP_NEEDED,
    STATUS_NO_SUITABLE_SOP,
    STATUS_SOP_FOUND,
)
 
logger = logging.getLogger(__name__)

# ==========================================
# Integration configuration
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

# Make sure the path matches your folder structure exactly
INDEX_DIR = BASE_DIR / "knowledge_base" / "faiss_index"

PRELIMINARY_THRESHOLD = 0.33
TOP_K = 3

# ==========================================
# Single-window integration
# ==========================================
def process_window(
    window,
    retriever,
    equipment_applicability=None,
    source_verified=False,
    threshold=PRELIMINARY_THRESHOLD,
):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    base = {
        "dataset_id": window.dataset_id,
        "window_id": window.window_id,
        "detected_scenario": window.detected_scenario,
        "seq_id": window.seq_id,
    }

    if window.initial_status == STATUS_NO_SOP_NEEDED:
        return SOPResult(**base, status=STATUS_NO_SOP_NEEDED)

    if window.initial_status == STATUS_MANUAL_REVIEW:
        return SOPResult(**base, status=STATUS_MANUAL_REVIEW)

    retrieval = retrieve_candidates(
        scenario=window.detected_scenario,
        context="",
        top_k=TOP_K,
        retriever=retriever,
    )

    retrieval_status = retrieval["retrieval_status"]

    if retrieval_status == "scenario_unidentified":
        return SOPResult(**base, status=STATUS_MANUAL_REVIEW)

    if retrieval_status == "no_suitable_sop":
        return SOPResult(**base, status=STATUS_NO_SUITABLE_SOP)

    eligible_candidates = [
        candidate
        for candidate in retrieval["candidates"]
        if (candidate["scenario_match"] is True and candidate["similarity_score"] >= threshold)
    ]

    if not eligible_candidates:
        return SOPResult(**base, status=STATUS_NO_SUITABLE_SOP)

    candidate = max(eligible_candidates, key=lambda item: item["similarity_score"])

    candidate_fields = {
        "candidate_sop_id": candidate["sop_id"],
        "candidate_sop_title": candidate["title"],
        "candidate_source": candidate["source"],
    }

    if equipment_applicability is None:
        return SOPResult(**base, status=STATUS_MANUAL_REVIEW, **candidate_fields)

    if equipment_applicability is False:
        return SOPResult(**base, status=STATUS_NO_SUITABLE_SOP)

    if not source_verified or not candidate["source"]:
        return SOPResult(**base, status=STATUS_NO_SUITABLE_SOP)

    if not candidate["steps"]:
        return SOPResult(**base, status=STATUS_NO_SUITABLE_SOP)

    return SOPResult(
        **base,
        status=STATUS_SOP_FOUND,
        sop_id=candidate["sop_id"],
        sop_title=candidate["title"],
        steps=list(candidate["steps"]),
        source=candidate["source"],
    )


# ==========================================
# Dataset integration
# ==========================================
def process_dataset(
    windows,
    retriever,
    applicability_by_key=None,
    verified_sources_by_key=None,
    threshold=PRELIMINARY_THRESHOLD,
):
    applicability_by_key = applicability_by_key or {}
    verified_sources_by_key = verified_sources_by_key or {}
    results = []

    for window in windows:
        result = process_window(
            window=window,
            retriever=retriever,
            equipment_applicability=applicability_by_key.get(window.key),
            source_verified=verified_sources_by_key.get(window.key, False),
            threshold=threshold,
        )
        results.append(result)

    return results


# ==========================================
# Save integration outputs
# ==========================================
def save_results(results, output_dir: Path):
    records = [result.to_dict() for result in results]
    output_dir.mkdir(parents=True, exist_ok=True)
    
    out_json = output_dir / "sop_results.json"
    out_csv = output_dir / "sop_results.csv"

    with out_json.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    fieldnames = list(records[0].keys()) if records else [
        "dataset_id", "window_id", "status", "detected_scenario", "seq_id",
        "candidate_sop_id", "candidate_sop_title", "candidate_source",
        "sop_id", "sop_title", "steps", "source",
    ]

    with out_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({
                key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict, tuple)) else value)
                for key, value in record.items()
            })
            # ==========================================
# Window dataclass + CSV adapter
# ==========================================
@dataclass
class Window:
    dataset_id: str
    window_id: str
    detected_scenario: str
    seq_id: str
    initial_status: str
    key: tuple
    culprit_sensors: tuple = () 
def adapt_file(diagnosis_csv_path, scenario_csv_path, dataset_id):
    """
    Reads both the diagnosis CSV and the scenario CSV, merges them by window_id,
    and creates Window objects with BOTH scenario and culprit_sensor.
    """
    dataset_id = dataset_id or ""
    windows = []

    # 1. Read Scenarios into a dictionary: {window_id: scenario}
    scenario_map = {}
    if Path(scenario_csv_path).exists():
        with open(scenario_csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                wid = str(row.get("window_id") or "").strip()
                scen = (row.get("scenario") or "").strip()
                if wid and scen:
                    scenario_map[wid] = scen

    # 2. Read Diagnosis and merge with Scenarios
    with open(diagnosis_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prediction = (row.get("prediction") or "").strip()
            window_id = str(row.get("window_id_start") or "").strip()
            seq_id = str(row.get("seq_id") or "").strip()
            culprit_sensor = (row.get("culprit_1_sensor") or "").strip()

            # Look up the scenario from the scenario_map
            detected_scenario = scenario_map.get(window_id, "")

            if prediction == "1" and culprit_sensor and detected_scenario:
                initial_status = ""
            elif prediction == "1":
                detected_scenario = ""
                initial_status = STATUS_MANUAL_REVIEW
            else:
                detected_scenario = ""
                initial_status = STATUS_NO_SOP_NEEDED

            windows.append(
                Window(
                    dataset_id=dataset_id,
                    window_id=window_id,
                    detected_scenario=detected_scenario,
                    seq_id=seq_id,
                    initial_status=initial_status,
                    key=(dataset_id, window_id),
                    culprit_sensors=(culprit_sensor,)
                )
            )

    return windows

def adapt_all(input_dir):
     
    input_dir = Path(input_dir)
    datasets = {}
    
    
    for csv_path in input_dir.glob("*.csv"):
       
        dataset_id = csv_path.name.replace("_diagnosis.csv", "")
        windows = adapt_file(csv_path, dataset_id=dataset_id)
        if windows:
            datasets[dataset_id] = windows
            
    return datasets

# ==========================================
# Main Entry Point for Pipeline
# ==========================================
def run_sop_integration(config_path: str) -> Path:
    """
    Executes the SOP retrieval and integration.
    Reads from 11_diagnosis, writes to 14_sop.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    dataset_name = cfg.get("name", "").lower()
    work_dir = project_root / cfg.get("work_dir", f"out/{dataset_name}")
    
    input_dir = work_dir / "11_diagnosis"
    output_dir = work_dir / "15_sop"

    logger.info(f"[{dataset_name.upper()}] Starting SOP integration from {input_dir}...")

    csv_path = input_dir / f"{dataset_name}_diagnosis.csv"
    
    if not csv_path.exists():
        logger.warning(f"[{dataset_name.upper()}] Diagnosis file not found: {csv_path}. Skipping SOP.")
        return output_dir

    # Load windows using your adapter (JSON is optional, we pass None)
    windows = adapt_file(csv_path, json_path=None, dataset_id=dataset_name)
    
    if not windows:
        logger.warning(f"[{dataset_name.upper()}] No windows found in diagnosis file.")
        return output_dir

    retriever = load_retriever(str(INDEX_DIR))

    results = process_dataset(windows=windows, retriever=retriever)
    save_results(results, output_dir)
    
    logger.info(f"[{dataset_name.upper()}] SOP integration completed. Saved to {output_dir}")
    return output_dir


# ==========================================
# TEST BLOCK (Runs only when clicking Play)
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "configs"

    for config_name in ["iot.json", "metro.json", "pump.json"]:
        try:
            run_sop_integration(str(config_dir / config_name))
        except Exception as exc:
            logger.error(f"[{config_name}] SOP integration failed: {exc}")