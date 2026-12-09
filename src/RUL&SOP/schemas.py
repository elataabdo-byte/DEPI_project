from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Optional

# Status constants
STATUS_NO_SOP_NEEDED = "no_sop_needed"
STATUS_MANUAL_REVIEW = "manual_review"
STATUS_NO_SUITABLE_SOP = "no_suitable_sop"
STATUS_SOP_FOUND = "sop_found"

VALID_STATUSES = {
    STATUS_NO_SOP_NEEDED,
    STATUS_MANUAL_REVIEW,
    STATUS_NO_SUITABLE_SOP,
    STATUS_SOP_FOUND,
}

NO_SCENARIO_VALUES = {"", "normal", "unknown", "none", "nan", "null"}
NO_SENSOR_VALUES = {"", "unknown", "none", "nan", "null"}
MAX_CULPRITS = 3


def clean(value: Any) -> Any:
    """Cleans strings and handles NaN values."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def clean_scenario(value: Any) -> Optional[str]:
    """Cleans and lowercases the scenario string."""
    value = clean(value)
    return str(value).lower() if value is not None else None


def clean_sensor(value: Any) -> Optional[str]:
    """Cleans the sensor string and removes invalid placeholders."""
    value = clean(value)
    if value is None or str(value).lower() in NO_SENSOR_VALUES:
        return None
    return str(value).strip()


def read_window_id(record: dict) -> int:
    """Extracts and validates the window_id from a record."""
    value = clean(record.get("window_id"))
    if value is None:
        value = clean(record.get("window_id_start"))
    if value is None:
        raise ValueError("Missing window_id")
    
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"Invalid window_id: {value}")
    return int(number)


def read_prediction(record: dict) -> int:
    """Extracts and validates the prediction (0 or 1)."""
    value = clean(record.get("prediction"))
    if value not in (0, 1, 0.0, 1.0, "0", "1"):
        raise ValueError(f"Invalid prediction: {value}")
    return int(value)


@dataclass(frozen=True)
class SOPQuery:
    """Represents a single anomaly window that needs an SOP."""
    dataset_id: str
    window_id: int
    prediction: int
    timestamp_start: str
    timestamp_end: str
    detected_scenario: Optional[str] = None
    culprit_sensors: tuple[str, ...] = ()
    seq_id: Optional[int] = None
    record_index: Optional[int] = None

    @property
    def key(self) -> tuple:
        if self.seq_id is not None:
            return self.dataset_id, "seq", self.seq_id
        if self.record_index is not None:
            return self.dataset_id, "row", self.record_index
        return self.dataset_id, self.window_id, self.timestamp_start

    @property
    def scenario_is_usable(self) -> bool:
        return (
            self.detected_scenario is not None
            and self.detected_scenario not in NO_SCENARIO_VALUES
        )

    @property
    def initial_status(self) -> Optional[str]:
        if self.prediction == 0:
            return STATUS_NO_SOP_NEEDED
        if not self.scenario_is_usable:
            return STATUS_MANUAL_REVIEW
        return None

    @classmethod
    def from_record(
        cls,
        record: dict,
        dataset_id: str,
        row_index: Optional[int] = None,
    ) -> "SOPQuery":
        """Factory method to create an SOPQuery from a CSV dictionary row."""
        if not isinstance(record, dict):
            raise TypeError("Record must be a dictionary")
        if not clean(dataset_id):
            raise ValueError("dataset_id is required")

        start = clean(record.get("timestamp_start"))
        end = clean(record.get("timestamp_end"))
        if start is None or end is None:
            raise ValueError("Missing window timestamps")

        raw_seq = clean(record.get("seq_id"))
        seq_id = int(raw_seq) if raw_seq is not None else None

        sensors = []
        for i in range(1, MAX_CULPRITS + 1):
            sensor = clean_sensor(record.get(f"culprit_{i}_sensor"))
            if sensor and sensor not in sensors:
                sensors.append(sensor)

        return cls(
            dataset_id=str(dataset_id).strip().lower(),
            window_id=read_window_id(record),
            prediction=read_prediction(record),
            timestamp_start=str(start),
            timestamp_end=str(end),
            detected_scenario=clean_scenario(record.get("detected_scenario")),
            culprit_sensors=tuple(sensors),
            seq_id=seq_id,
            record_index=row_index,
        )


@dataclass(frozen=True)
class SOPDocument:
    """Represents a parsed SOP file from the knowledge base."""
    sop_id: str
    title: str
    scenario: str
    when_to_use: str
    steps: tuple
    safety_note: Optional[str]
    source: Any

    @classmethod
    def from_dict(cls, data: dict) -> "SOPDocument":
        if not isinstance(data, dict):
            raise TypeError("SOP data must be a dictionary")

        required = ("sop_id", "title", "scenario", "when_to_use", "steps", "source")
        missing = [key for key in required if clean(data.get(key)) is None]
        if missing:
            raise ValueError(f"Missing SOP fields: {missing}")

        steps = data["steps"]
        if not isinstance(steps, (list, tuple)) or not steps:
            raise ValueError("SOP steps must be a non-empty list")

        return cls(
            sop_id=str(data["sop_id"]).strip(),
            title=str(data["title"]).strip(),
            scenario=str(data["scenario"]).strip().lower(),
            when_to_use=str(data["when_to_use"]).strip(),
            steps=tuple(steps),
            safety_note=clean(data.get("safety_note")),
            source=data["source"],
        )


@dataclass
class SOPResult:
    """Represents the final decision and output for a single anomaly."""
    dataset_id: str
    window_id: int
    status: str
    detected_scenario: Optional[str] = None
    seq_id: Optional[int] = None
    candidate_sop_id: Optional[str] = None
    candidate_sop_title: Optional[str] = None
    candidate_source: Any = None
    sop_id: Optional[str] = None
    sop_title: Optional[str] = None
    steps: Optional[list] = None
    source: Any = None

    def __post_init__(self):
        """Validates the state of the result based on its status."""
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {self.status}")

        approved = (self.sop_id, self.sop_title, self.steps, self.source)
        candidate = (
            self.candidate_sop_id,
            self.candidate_sop_title,
            self.candidate_source,
        )

        if self.status == STATUS_SOP_FOUND:
            if not all(approved):
                raise ValueError("Status 'sop_found' requires ID, title, steps, and source.")
            if any(candidate):
                raise ValueError("Use approved SOP fields for 'sop_found', not candidate fields.")
        else:
            if any(approved):
                raise ValueError("Only 'sop_found' status can contain executable steps and approved fields.")
            if any(candidate) and self.status != STATUS_MANUAL_REVIEW:
                raise ValueError("Candidate metadata is only valid for 'manual_review' status.")

    def to_dict(self) -> dict:
        """Converts the dataclass to a dictionary for CSV/JSON saving."""
        return asdict(self)