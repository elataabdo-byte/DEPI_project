"""
Decide the SOP result for one diagnosis window, using the scenario AND the sensor type.

Uses schemas.py unchanged (SOPQuery, SOPResult, SOPDocument). Needs: pip install pyyaml

Each SOP step starts with a sensor-type label (see STEP_LABELS). The sensor types an SOP covers are read
from those labels, so the SOP file is the only place that says what it covers. When a window gets
sop_found, only the steps of its sensor's type plus the "All sensor types" steps are returned.

Decision order (follows coverage_gaps.yaml):
    prediction = 0                                   -> no_sop_needed        (no_anomaly)
    scenario normal / empty                          -> manual_review        (scenario_normal_or_unknown)
    no SOP for the scenario                          -> no_suitable_sop      (no_sop_for_scenario)
    sensor type unknown                              -> manual_review + candidate (sensor_type_unknown)
    known type, SOP has no referenced steps for it   -> no_suitable_sop      (no_steps_for_sensor_type)
    known type, equipment not confirmed              -> manual_review + candidate (equipment_unconfirmed)
    known type, confirmed AND retrieval approved     -> sop_found            (confirmed)

The primary sensor is the first culprit sensor of the window.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from schemas import (
    STATUS_MANUAL_REVIEW,
    STATUS_NO_SOP_NEEDED,
    STATUS_NO_SUITABLE_SOP,
    STATUS_SOP_FOUND,
    SOPDocument,
    SOPQuery,
    SOPResult,
)

# Keep in sync with STEP_LABELS in check_sops.py.
STEP_LABELS = {
    "Pressure sensors": "pressure",
    "Temperature sensors": "temperature",
    "Current sensors": "current",
    "All sensor types": None,
}
LABEL_RE = re.compile(r"^(" + "|".join(re.escape(k) for k in STEP_LABELS) + r"): ")


def step_type(step: str) -> Optional[str]:
    """Determines the sensor type a step is written for (or None for general)."""
    match = LABEL_RE.match(step)
    if not match:
        raise ValueError(f"SOP step has no sensor-type label: {step[:60]}")
    return STEP_LABELS[match.group(1)]


NEXT_ACTION = {
    "no_anomaly": "",
    "scenario_normal_or_unknown": "Anomaly without a usable scenario: manual inspection.",
    "no_sop_for_scenario": "No SOP exists for this scenario: manual inspection.",
    "sensor_type_unknown": "Confirm the sensor type with the maintenance owner before using the candidate SOP.",
    "no_steps_for_sensor_type": "No referenced procedure exists for this sensor type: manual inspection.",
    "equipment_unconfirmed": "Sensor type is known, but the maintenance owner has not confirmed the equipment: review the candidate SOP.",
    "confirmed": "Follow the SOP steps under the site safety procedures and the OEM instructions.",
}


@dataclass(frozen=True)
class Decision:
    result: SOPResult
    reason: str
    next_action: str
    primary_sensor: Optional[str]
    sensor_type: Optional[str]


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class Resolver:
    def __init__(self, kb_dir: Path):
        self.kb_dir = Path(kb_dir)
        self.sops = {}
        
        # 1. Load SOPs
        sops_folder = self.kb_dir / "SOPs"
        if not sops_folder.exists():
            raise FileNotFoundError(f"SOPs folder not found at {sops_folder}")
            
        for path in sorted(sops_folder.glob("*.yaml")):
            sop = SOPDocument.from_dict(_read_yaml(path))
            self.sops[sop.scenario] = sop

        # 2. Map sensor types covered by each SOP
        self.sop_sensor_types = {
            sop.sop_id: {step_type(s) for s in sop.steps if step_type(s)} 
            for sop in self.sops.values()
        }

        # 3. Load Sensor Scope
        scope_path = self.kb_dir / "sensor_scope.yaml"
        if not scope_path.exists():
            raise FileNotFoundError(f"Missing sensor_scope.yaml at {scope_path}")
            
        scope_data = _read_yaml(scope_path)
        self.sensor_types = {
            dataset: {name.lower(): kind for name, kind in (entry.get("sensors") or {}).items()}
            for dataset, entry in scope_data["sensor_types"].items()
        }

        # 4. Load Equipment Confirmations
        conf_path = self.kb_dir / "equipment_confirmations.yaml"
        if not conf_path.exists():
            raise FileNotFoundError(f"Missing equipment_confirmations.yaml at {conf_path}")
            
        conf = _read_yaml(conf_path)
        self.retrieval_approved = conf.get("retrieval_acceptance_approved") is True
        self.confirmations = {
            (c["dataset_id"].lower(), c["sensor"].lower(), c["sop_id"])
            for c in (conf.get("confirmations") or [])
            if c.get("confirmed_by") and c.get("date")
        }

    def steps_for(self, sop: SOPDocument, stype: str) -> list:
        """Returns steps for the specific sensor type plus general steps."""
        return [s for s in sop.steps if step_type(s) in (stype, None)]

    def sensor_type(self, dataset_id: str, sensor: str) -> Optional[str]:
        if not sensor:
            return None
        return self.sensor_types.get(dataset_id, {}).get(sensor.lower())

    def resolve(self, query: SOPQuery) -> Decision:
        base = dict(
            dataset_id=query.dataset_id,
            window_id=query.window_id,
            detected_scenario=query.detected_scenario,
            seq_id=query.seq_id,
        )
        sensor = query.culprit_sensors[0] if query.culprit_sensors else None

        def done(result: SOPResult, reason: str, stype: Optional[str] = None) -> Decision:
            return Decision(result, reason, NEXT_ACTION[reason], sensor, stype)

        # Logic Tree
        if query.initial_status == STATUS_NO_SOP_NEEDED:
            return done(SOPResult(status=STATUS_NO_SOP_NEEDED, **base), "no_anomaly")
            
        if query.initial_status == STATUS_MANUAL_REVIEW:
            return done(SOPResult(status=STATUS_MANUAL_REVIEW, **base), "scenario_normal_or_unknown")

        sop = self.sops.get(query.detected_scenario)
        if sop is None:
            return done(SOPResult(status=STATUS_NO_SUITABLE_SOP, **base), "no_sop_for_scenario")

        candidate = dict(
            candidate_sop_id=sop.sop_id,
            candidate_sop_title=sop.title,
            candidate_source=sop.source,
        )
        stype = self.sensor_type(query.dataset_id, sensor)

        if stype is None:
            return done(SOPResult(status=STATUS_MANUAL_REVIEW, **candidate, **base), "sensor_type_unknown")

        if stype not in self.sop_sensor_types.get(sop.sop_id, set()):
            return done(SOPResult(status=STATUS_NO_SUITABLE_SOP, **base), "no_steps_for_sensor_type", stype)

        confirmed = (query.dataset_id, sensor.lower(), sop.sop_id) in self.confirmations
        if confirmed and self.retrieval_approved:
            return done(
                SOPResult(
                    status=STATUS_SOP_FOUND,
                    sop_id=sop.sop_id,
                    sop_title=sop.title,
                    steps=self.steps_for(sop, stype),
                    source=sop.source,
                    **base,
                ),
                "confirmed",
                stype,
            )

        return done(SOPResult(status=STATUS_MANUAL_REVIEW, **candidate, **base), "equipment_unconfirmed", stype)