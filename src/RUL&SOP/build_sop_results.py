"""
Build the SOP results for Streamlit from the diagnosis files of the 3 datasets.

Put this file next to schemas.py and sop_resolver.py, then run:
    python build_sop_results.py
    python build_sop_results.py --split
(defaults: --kb knowledge_base --diag database --out results/sop_results.json --csv results/sop_results.csv;
 --split also writes results/sop_<dataset>_results.csv and .json for pump, metro and iot)

Needs: pip install pyyaml

Each row = the SOPResult fields from schemas.py (unchanged) plus the extra fields an alert needs:
reason, next_action, timestamps, confidence_level, primary_sensor, sensor_type, culprit_sensors.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from schemas import SOPQuery, clean
from sop_resolver import Resolver

DATASETS = {
    "pump": "pump_diag_json.json",
    "metro": "metro_diag_json.json",
    "iot": "iot_diag_json.json",
}

def load_records(diag_dir, dataset_id, filename):
    """Read the diagnosis JSON (it has detected_scenario, which the SOP decision needs).

    If <dataset>_diagnosis.csv is in the same folder and matches the JSON row by row (same number of rows, same
    window id, same timestamps), the CSV fills seq_id. The CSV has no detected_scenario, so it cannot replace the JSON.
    A CSV that does not match is ignored with a warning.
    """
    diag_dir = Path(diag_dir)
    records = json.loads((diag_dir / filename).read_text(encoding="utf-8"))
    csv_path = diag_dir / f"{dataset_id}_diagnosis.csv"
    if not csv_path.exists():
        return records
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    def same(r, j):
        return (
            str(clean(j.get("window_id"))) == str(clean(r.get("window_id_start")))
            and str(j.get("timestamp_start")) == str(r.get("timestamp_start"))
            and str(j.get("timestamp_end")) == str(r.get("timestamp_end"))
        )
    if len(csv_rows) != len(records) or not all(same(r, j) for r, j in zip(csv_rows, records)):
        print(f"WARNING: {csv_path.name} does not match {filename} row by row; the CSV is ignored.")
        return records
    for r, j in zip(csv_rows, records):
        if clean(j.get("seq_id")) is None and clean(r.get("seq_id")) is not None:
            j["seq_id"] = r["seq_id"]
    return records


def build_row(record, query, decision):
    row = {
        "dataset_id": query.dataset_id,
        "window_id": query.window_id,
        "status": decision.result.status,
        "reason": decision.reason,
        "next_action": decision.next_action,
        "detected_scenario": query.detected_scenario,
        "timestamp_start": query.timestamp_start,
        "timestamp_end": query.timestamp_end,
        "confidence_level": clean(record.get("confidence_level")),
        "primary_sensor": decision.primary_sensor,
        "sensor_type": decision.sensor_type,
        "culprit_sensors": list(query.culprit_sensors),
    }
    for key, value in decision.result.to_dict().items():
        row.setdefault(key, value)
    return row


def write_csv(rows, path):
    """Flat CSV: list fields are joined with ' | '. utf-8-sig so Excel opens Arabic text correctly."""
    flat = []
    for row in rows:
        item = dict(row)
        for key, value in item.items():
            if isinstance(value, (list, tuple)):
                item[key] = " | ".join(str(x) for x in value)
        flat.append(item)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        writer.writeheader()
        writer.writerows(flat)


def run(kb_dir, diag_dir):
    resolver = Resolver(kb_dir)
    rows, summary = [], {}
    for dataset_id, filename in DATASETS.items():
        records = load_records(diag_dir, dataset_id, filename)
        by_status, by_reason = Counter(), Counter()
        for i, record in enumerate(records):
            query = SOPQuery.from_record(record, dataset_id, row_index=i)
            decision = resolver.resolve(query)
            rows.append(build_row(record, query, decision))
            by_status[decision.result.status] += 1
            by_reason[decision.reason] += 1
        summary[dataset_id] = {"status": dict(by_status), "reason": dict(by_reason)}
    return rows, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kb", default="knowledge_base", help="knowledge base folder (has sops/ and the yaml files)")
    p.add_argument("--diag", default="database", help="folder with the *_diag_json.json files")
    p.add_argument("--out", default="results/sop_results.json")
    p.add_argument("--csv", default="results/sop_results.csv", help="flat CSV copy ('' to skip)")
    p.add_argument("--split", action="store_true", help="also write sop_<dataset>_results.csv per dataset")
    a = p.parse_args()

    rows, summary = run(a.kb, a.diag)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    Path(a.out).write_text(
        json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if a.csv:
        write_csv(rows, a.csv)
    if a.split:
        out_dir = Path(a.out).parent
        for dataset_id in DATASETS:
            part = [r for r in rows if r["dataset_id"] == dataset_id]
            write_csv(part, out_dir / f"sop_{dataset_id}_results.csv")
            (out_dir / f"sop_{dataset_id}_results.json").write_text(
                json.dumps({"summary": {dataset_id: summary[dataset_id]}, "results": part}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    print(json.dumps(summary, indent=2))
    print(f"wrote {len(rows)} results to {a.out}")
