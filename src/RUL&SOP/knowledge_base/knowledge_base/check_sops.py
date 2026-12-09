import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

import yaml

FIELDS = ["sop_id", "title", "scenario", "when_to_use", "steps", "safety_note", "source"]
STEP_REF = re.compile(r"\[(REF-\d+)[ \]]")
SOURCE_REF = re.compile(r"^(REF-\d+):")
BANNED = re.compile(r"\[span_\d+\]|start_span|end_span")
SUPPORT_FILES = ["references.yaml", "sop_template.yaml", "sensor_notes.yaml", "coverage_gaps.yaml", "sensor_scope.yaml", "equipment_confirmations.yaml"]
# Step labels, one per sensor type, plus the general one. Keep in sync with sop_resolver.py.
STEP_LABELS = {
    "Pressure sensors": "pressure",
    "Temperature sensors": "temperature",
    "Current sensors": "current",
    "All sensor types": None,
}
LABEL_RE = re.compile(r"^(" + "|".join(re.escape(k) for k in STEP_LABELS) + r"): ")


def load(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check_sop(path, known_refs):
    errors = []
    text = path.read_text(encoding="utf-8")
    if BANNED.search(text):
        errors.append(f"{path.name}: contains citation-tool markup such as [span_0]")
    try:
        sop = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [f"{path.name}: invalid YAML ({exc})"]
    if not isinstance(sop, dict) or list(sop.keys()) != FIELDS:
        return [f"{path.name}: fields must be exactly {FIELDS}"]
    if sop["sop_id"] != path.stem:
        errors.append(f"{path.name}: sop_id does not match the file name")
    for field in ("title", "scenario", "when_to_use"):
        if not str(sop[field]).strip():
            errors.append(f"{path.name}: {field} is empty")
    if not isinstance(sop["steps"], list) or not sop["steps"]:
        return errors + [f"{path.name}: steps must be a non-empty list"]
    for number, step in enumerate(sop["steps"], start=1):
        if not LABEL_RE.match(step):
            errors.append(f"{path.name}: step {number} does not start with a sensor-type label {list(STEP_LABELS)}")
        refs = STEP_REF.findall(step)
        if not refs:
            errors.append(f"{path.name}: step {number} has no reference")
        for ref in refs:
            if ref not in known_refs:
                errors.append(f"{path.name}: step {number} cites unknown {ref}")
    if sop["safety_note"]:
        refs = STEP_REF.findall(sop["safety_note"])
        if not refs:
            errors.append(f"{path.name}: safety_note has no reference")
        for ref in refs:
            if ref not in known_refs:
                errors.append(f"{path.name}: safety_note cites unknown {ref}")
    if not isinstance(sop["source"], list) or not sop["source"]:
        errors.append(f"{path.name}: source must be a non-empty list")
    else:
        for item in sop["source"]:
            match = SOURCE_REF.match(item)
            if not match or match.group(1) not in known_refs:
                errors.append(f"{path.name}: source entry does not start with a known reference: {item[:40]}")
    return errors


def sop_step_types(path):
    types = set()
    for step in load(path)["steps"]:
        match = LABEL_RE.match(step)
        if match and STEP_LABELS[match.group(1)]:
            types.add(STEP_LABELS[match.group(1)])
    return types


def check_scope(folder, parsed, sop_files):
    """sensor_scope.yaml types must match sensor_notes.yaml and every type used must have steps in every SOP."""
    errors = []
    scope = parsed.get("sensor_scope.yaml") or {}
    notes = parsed.get("sensor_notes.yaml") or {}
    types = scope.get("sensor_types") or {}
    used = set()
    for dataset, entry in types.items():
        used |= set((entry.get("sensors") or {}).values())
    for bad in used - set(v for v in STEP_LABELS.values() if v):
        errors.append(f"sensor_scope.yaml uses type {bad} but no step label exists for it")
    metro_notes = {s["name"] for s in (notes.get("metro") or {}).get("sensors", [])}
    metro_scope = set(((types.get("metro") or {}).get("sensors")) or {})
    if metro_notes != metro_scope:
        errors.append(f"metro sensors differ between sensor_notes.yaml and sensor_scope.yaml: {sorted(metro_notes ^ metro_scope)}")
    if (types.get("pump") or {}).get("sensors"):
        errors.append("pump must have no recorded sensor types until a source documents them")
    iot_notes = {s["name"] for s in (notes.get("iot") or {}).get("sensors", [])}
    iot_scope = set(((types.get("iot") or {}).get("sensors")) or {})
    if iot_notes != iot_scope:
        errors.append(f"iot sensors differ between sensor_notes.yaml and sensor_scope.yaml: {sorted(iot_notes ^ iot_scope)}")
    for path in sop_files:
        missing = used - sop_step_types(path)
        if missing:
            errors.append(f"{path.name}: no steps for sensor type(s) {sorted(missing)} that sensor_scope.yaml uses")
    return errors


def check_refs_used(refs_data, sop_files):
    """Every reference except dataset documentation must be cited by at least one SOP."""
    errors = []
    cited = set()
    for path in sop_files:
        cited |= set(re.findall(r"REF-\d+", path.read_text(encoding="utf-8")))
    for item in refs_data.get("references", []):
        if item.get("type") != "dataset_documentation" and item["ref_id"] not in cited:
            errors.append(f"{item['ref_id']} is in references.yaml but no SOP cites it")
    return errors


def check_build(folder, sop_files):
    errors = []
    script = folder / "build_sops.py"
    if not script.exists():
        return ["build_sops.py is missing"]
    namespace = {"__file__": str(script), "__name__": "build_sops_check"}
    exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), namespace)
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            namespace["build"](tmp)
        built = {p.name: p.read_bytes() for p in Path(tmp).glob("SOP-*.yaml")}
    actual = {p.name: p.read_bytes() for p in sop_files}
    if set(built) != set(actual):
        errors.append(f"build_sops.py makes {sorted(built)} but sops/ holds {sorted(actual)}")
    for name in set(built) & set(actual):
        if built[name] != actual[name]:
            errors.append(f"{name}: build_sops.py output differs from the file in sops/")
    return errors


def main(folder):
    folder = Path(folder)
    errors = []
    parsed = {}
    for name in SUPPORT_FILES:
        try:
            parsed[name] = load(folder / name)
        except Exception as exc:
            errors.append(f"{name}: cannot be read ({exc})")
    refs_data = parsed.get("references.yaml") or {}
    known_refs = {item["ref_id"] for item in refs_data.get("references", [])}
    if not known_refs:
        errors.append("references.yaml has no references")
    sop_files = sorted((folder / "sops").glob("SOP-*.yaml"))
    if not sop_files:
        errors.append("no SOP-*.yaml files found in sops/")
    scenarios = {}
    for path in sop_files:
        errors.extend(check_sop(path, known_refs))
        try:
            scenarios.setdefault(load(path)["scenario"], []).append(path.stem)
        except Exception:
            pass
    for scenario, ids in scenarios.items():
        if len(ids) > 1:
            errors.append(f"scenario {scenario} has more than one SOP: {ids}")
    coverage = (parsed.get("coverage_gaps.yaml") or {}).get("coverage", [])
    covered = {item["sop_id"]: item["scenario"] for item in coverage}
    for path in sop_files:
        if path.stem not in covered:
            errors.append(f"{path.stem} is not listed in coverage_gaps.yaml")
    for sop_id, scenario in covered.items():
        if sop_id not in {p.stem for p in sop_files}:
            errors.append(f"coverage_gaps.yaml lists {sop_id} but no such file exists")
        elif scenarios.get(scenario) != [sop_id]:
            errors.append(f"coverage_gaps.yaml maps {scenario} to {sop_id} but the file says otherwise")
    errors.extend(check_scope(folder, parsed, sop_files))
    errors.extend(check_refs_used(refs_data, sop_files))
    errors.extend(check_build(folder, sop_files))
    for line in errors:
        print(line)
    if not errors:
        print(f"OK: {len(sop_files)} SOP files, {len(known_refs)} references, build_sops.py reproduces sops/ exactly")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
