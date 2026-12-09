"""
Tests for sop_resolver.py. Run next to schemas.py:
    python test_resolver.py
    KB_DIR=knowledge_base DIAG_DIR=database python test_resolver.py     (to point at other folders)
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from build_sop_results import DATASETS, run
from schemas import SOPQuery
from sop_resolver import Resolver

KB_DIR = Path(os.environ.get("KB_DIR", "knowledge_base"))
DIAG_DIR = Path(os.environ.get("DIAG_DIR", "database"))


def make_query(dataset="metro", scenario="shift", sensor="TP3", prediction=1):
    record = {
        "window_id": 1,
        "timestamp_start": "2020-01-01 00:00:00",
        "timestamp_end": "2020-01-01 00:10:00",
        "prediction": prediction,
        "detected_scenario": scenario,
        "culprit_1_sensor": sensor,
    }
    return SOPQuery.from_record(record, dataset, row_index=0)


class DecisionBranches(unittest.TestCase):
    def setUp(self):
        self.resolver = Resolver(KB_DIR)

    def check(self, query, status, reason, candidate=None):
        d = self.resolver.resolve(query)
        self.assertEqual((d.result.status, d.reason), (status, reason))
        self.assertEqual(d.result.candidate_sop_id, candidate)
        return d

    def test_no_anomaly(self):
        self.check(make_query(prediction=0), "no_sop_needed", "no_anomaly")

    def test_scenario_normal(self):
        self.check(make_query(scenario="normal"), "manual_review", "scenario_normal_or_unknown")

    def test_scenario_without_sop(self):
        self.check(make_query(scenario="repeated_noise"), "no_suitable_sop", "no_sop_for_scenario")

    def test_unknown_sensor_type_pump(self):
        self.check(make_query("pump", "sudden_fault", "sensor_51"), "manual_review", "sensor_type_unknown", "SOP-SUDDEN-FAULT-01")

    def test_unknown_sensor_type_iot(self):
        self.check(make_query("iot", "shift", "water_level"), "manual_review", "sensor_type_unknown", "SOP-SHIFT-01")

    def test_iot_temperature_sensors_are_confirmed_in_the_pilot(self):
        for sensor in ("water_temp", "DHT_temp"):
            for scenario in ("shift", "drift", "sudden_fault"):
                d = self.check(make_query("iot", scenario, sensor), "sop_found", "confirmed")
                self.assertEqual(d.sensor_type, "temperature")
                self.assertTrue(d.result.steps)
                self.assertTrue(all(s.startswith(("Temperature sensors:", "All sensor types:")) for s in d.result.steps))

    def test_iot_water_level_is_never_sop_found(self):
        d = self.check(make_query("iot", "shift", "water_level"), "manual_review", "sensor_type_unknown", "SOP-SHIFT-01")
        self.assertFalse(d.result.steps)

    def test_iot_anomaly_with_scenario_normal_is_manual_review(self):
        for sensor in ("water_temp", "DHT_temp", "water_level"):
            self.check(make_query("iot", "normal", sensor), "manual_review", "scenario_normal_or_unknown")

    def test_pressure_sensor_equipment_unconfirmed(self):
        # SOP-SUDDEN-FAULT-01 has no pilot confirmation for metro, so it stays manual_review.
        d = self.check(make_query("metro", "sudden_fault", "TP3"), "manual_review", "equipment_unconfirmed", "SOP-SUDDEN-FAULT-01")
        self.assertEqual(d.sensor_type, "pressure")
        self.assertIsNone(d.result.steps)

    def test_drift_pressure_sensor_is_confirmed_in_the_pilot(self):
        d = self.check(make_query("metro", "drift", "TP3"), "sop_found", "confirmed")
        self.assertEqual(d.sensor_type, "pressure")
        self.assertTrue(d.result.steps)

    def test_temperature_sensor_is_covered(self):
        d = self.check(make_query("metro", "sudden_fault", "Oil_temperature"), "manual_review", "equipment_unconfirmed", "SOP-SUDDEN-FAULT-01")
        self.assertEqual(d.sensor_type, "temperature")

    def test_temperature_sensor_is_confirmed_in_the_pilot(self):
        d = self.check(make_query("metro", "shift", "Oil_temperature"), "sop_found", "confirmed")
        self.assertEqual(d.sensor_type, "temperature")

    def test_current_sensor_is_covered(self):
        d = self.check(make_query("metro", "sudden_fault", "Motor_current"), "manual_review", "equipment_unconfirmed", "SOP-SUDDEN-FAULT-01")
        self.assertEqual(d.sensor_type, "current")

    def test_known_type_without_steps_in_the_sop_is_no_suitable_sop(self):
        """Simulate a documented sensor of a type no SOP step is written for."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        shutil.copytree(KB_DIR / "sops", tmp / "sops")
        scope = yaml.safe_load((KB_DIR / "sensor_scope.yaml").read_text(encoding="utf-8"))
        scope["sensor_types"]["metro"]["sensors"]["Vib1"] = "vibration"
        (tmp / "sensor_scope.yaml").write_text(yaml.safe_dump(scope), encoding="utf-8")
        shutil.copy(KB_DIR / "equipment_confirmations.yaml", tmp / "equipment_confirmations.yaml")
        d = Resolver(tmp).resolve(make_query("metro", "shift", "Vib1"))
        self.assertEqual((d.result.status, d.reason, d.sensor_type), ("no_suitable_sop", "no_steps_for_sensor_type", "vibration"))

    def test_missing_sensor_is_unknown_type(self):
        self.check(make_query("metro", "shift", None), "manual_review", "sensor_type_unknown", "SOP-SHIFT-01")

    def test_sensor_name_is_case_insensitive(self):
        self.check(make_query("metro", "shift", "tp3"), "sop_found", "confirmed")


class Confirmation(unittest.TestCase):
    """sop_found needs a confirmation AND approved retrieval acceptance."""

    def kb_copy(self, approved, with_entry, sensor="TP3", sop_id="SOP-SHIFT-01"):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        shutil.copytree(KB_DIR / "sops", tmp / "sops")
        shutil.copy(KB_DIR / "sensor_scope.yaml", tmp / "sensor_scope.yaml")
        entries = [{
            "dataset_id": "metro", "sensor": sensor, "sop_id": sop_id,
            "confirmed_by": "test owner", "date": "2026-01-01",
        }] if with_entry else []
        (tmp / "equipment_confirmations.yaml").write_text(
            yaml.safe_dump({"retrieval_acceptance_approved": approved, "confirmations": entries}), encoding="utf-8")
        return tmp

    def test_both_conditions_give_sop_found(self):
        d = Resolver(self.kb_copy(True, True)).resolve(make_query("metro", "shift", "TP3"))
        self.assertEqual((d.result.status, d.reason), ("sop_found", "confirmed"))
        self.assertTrue(d.result.steps)
        self.assertIsNone(d.result.candidate_sop_id)

    def test_steps_are_limited_to_the_sensor_type(self):
        cases = {
            ("TP3", "pressure", "Pressure sensors: "),
            ("Oil_temperature", "temperature", "Temperature sensors: "),
            ("Motor_current", "current", "Current sensors: "),
        }
        every_label = ("Pressure sensors: ", "Temperature sensors: ", "Current sensors: ")
        for sensor, stype, label in cases:
            with self.subTest(sensor=sensor):
                d = Resolver(self.kb_copy(True, True, sensor, "SOP-SHIFT-01")).resolve(make_query("metro", "shift", sensor))
                self.assertEqual(d.result.status, "sop_found")
                self.assertEqual(d.sensor_type, stype)
                for step in d.result.steps:
                    own = step.startswith(label) or step.startswith("All sensor types: ")
                    self.assertTrue(own, step[:70])
                    for other in every_label:
                        if other != label:
                            self.assertFalse(step.startswith(other))
                self.assertTrue(any(s.startswith(label) for s in d.result.steps))
                self.assertTrue(any(s.startswith("All sensor types: ") for s in d.result.steps))

    def test_confirmation_without_approved_retrieval_stays_manual_review(self):
        d = Resolver(self.kb_copy(False, True)).resolve(make_query("metro", "shift", "TP3"))
        self.assertEqual(d.result.status, "manual_review")

    def test_approved_retrieval_without_confirmation_stays_manual_review(self):
        d = Resolver(self.kb_copy(True, False)).resolve(make_query("metro", "shift", "TP3"))
        self.assertEqual(d.result.status, "manual_review")

    def test_confirmation_is_per_sensor(self):
        d = Resolver(self.kb_copy(True, True)).resolve(make_query("metro", "shift", "Reservoirs"))
        self.assertEqual(d.result.status, "manual_review")


class RegistryConsistency(unittest.TestCase):
    def test_metro_sensors_match_sensor_notes(self):
        notes = yaml.safe_load((KB_DIR / "sensor_notes.yaml").read_text(encoding="utf-8"))
        scope = yaml.safe_load((KB_DIR / "sensor_scope.yaml").read_text(encoding="utf-8"))
        self.assertEqual(
            {s["name"] for s in notes["metro"]["sensors"]},
            set(scope["sensor_types"]["metro"]["sensors"]),
        )

    def test_pump_has_no_recorded_types(self):
        scope = yaml.safe_load((KB_DIR / "sensor_scope.yaml").read_text(encoding="utf-8"))
        self.assertEqual(scope["sensor_types"]["pump"]["sensors"], {})

    def test_iot_records_only_the_two_documented_temperature_sensors(self):
        notes = yaml.safe_load((KB_DIR / "sensor_notes.yaml").read_text(encoding="utf-8"))
        scope = yaml.safe_load((KB_DIR / "sensor_scope.yaml").read_text(encoding="utf-8"))
        self.assertEqual(scope["sensor_types"]["iot"]["sensors"], {"water_temp": "temperature", "DHT_temp": "temperature"})
        self.assertEqual({s["name"] for s in notes["iot"]["sensors"]}, set(scope["sensor_types"]["iot"]["sensors"]))

    def test_every_sop_covers_every_recorded_sensor_type(self):
        scope = yaml.safe_load((KB_DIR / "sensor_scope.yaml").read_text(encoding="utf-8"))
        recorded = {k for e in scope["sensor_types"].values() for k in e["sensors"].values()}
        resolver = Resolver(KB_DIR)
        for sop_id, covered in resolver.sop_sensor_types.items():
            self.assertTrue(recorded <= covered, (sop_id, recorded - covered))


@unittest.skipUnless(all((DIAG_DIR / f).exists() for f in DATASETS.values()), "diagnosis files not found (set DIAG_DIR)")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.summary = run(KB_DIR, DIAG_DIR)

    def test_total_windows(self):
        self.assertEqual(len(self.rows), 23484)

    def test_sop_found_only_for_confirmed_metro_windows(self):
        found = [r for r in self.rows if r["status"] == "sop_found"]
        self.assertTrue(found)
        for r in found:
            self.assertEqual(r["dataset_id"], "metro", r)
            self.assertIn(r["detected_scenario"], ("shift", "drift"), r)

    def test_steps_are_returned_only_with_sop_found(self):
        for r in self.rows:
            if r["status"] == "sop_found":
                self.assertTrue(r["steps"], r)
            else:
                self.assertFalse(r["steps"], r)

    def test_seq_id_comes_from_the_csv_when_it_matches(self):
        csv_files = [DIAG_DIR / f"{d}_diagnosis.csv" for d in DATASETS]
        if not all(p.exists() for p in csv_files):
            self.skipTest("diagnosis CSV files not found")
        for r in self.rows:
            self.assertIsNotNone(r["seq_id"], r)

    def test_no_sop_needed_counts(self):
        got = {d: s["status"].get("no_sop_needed") for d, s in self.summary.items()}
        self.assertEqual(got, {"pump": 2837, "metro": 18334, "iot": 252})

    def test_every_anomaly_has_a_reason_and_next_action(self):
        for r in self.rows:
            if r["status"] != "no_sop_needed":
                self.assertTrue(r["reason"] and r["next_action"], r)

    def test_alert_fields_are_filled(self):
        for r in self.rows:
            if r["status"] != "no_sop_needed":
                self.assertTrue(r["timestamp_start"] and r["timestamp_end"] and r["primary_sensor"], r)

    def test_pump_covered_scenarios_need_sensor_type_confirmation(self):
        pump = self.summary["pump"]["reason"]
        self.assertEqual(pump.get("sensor_type_unknown"), 298)
        self.assertNotIn("equipment_unconfirmed", pump)


if __name__ == "__main__":
    unittest.main(verbosity=2)
