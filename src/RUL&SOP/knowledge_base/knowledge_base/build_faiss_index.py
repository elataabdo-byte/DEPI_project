import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

REQUIRED_FIELDS = (
    "sop_id",
    "title",
    "scenario",
    "when_to_use",
    "steps",
    "safety_note",
    "source",
)

REFERENCE_PATTERN = re.compile(r"\bREF-\d+\b")


def find_knowledge_base(script_dir, requested_dir=None):
    if requested_dir:
        root = Path(requested_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f"Knowledge-base folder not found: {root}"
            )
        return root

    candidates = [
        script_dir,
        script_dir / "Knowledge_Base",
        script_dir / "knowledge_base",
    ]

    for candidate in candidates:
        if (candidate / "sops").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not find a folder containing sops/. "
        "Pass its path with --kb-dir."
    )


def load_yaml(path):
    try:
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML in {path.name}: {exc}"
        ) from exc


def load_reference_ids(references_path):
    if not references_path.is_file():
        raise FileNotFoundError(
            f"Missing {references_path.name} in the knowledge-base folder."
        )

    raw_text = references_path.read_text(encoding="utf-8")
    data = load_yaml(references_path)

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("references"), list)
    ):
        raise ValueError(
            "references.yaml must contain a top-level 'references' list."
        )

    reference_ids = set(REFERENCE_PATTERN.findall(raw_text))

    if not reference_ids:
        raise ValueError(
            "No REF-XX identifiers were found in references.yaml."
        )

    return reference_ids


def load_sops(sops_dir, reference_ids):
    if not sops_dir.is_dir():
        raise FileNotFoundError(
            f"SOP folder not found: {sops_dir}"
        )

    paths = sorted(
        list(sops_dir.glob("SOP-*.yaml"))
        + list(sops_dir.glob("SOP-*.yml"))
    )

    if not paths:
        raise ValueError(
            f"No SOP-*.yaml files found in {sops_dir}"
        )

    documents = []
    seen_ids = set()

    for path in paths:
        data = load_yaml(path)

        if not isinstance(data, dict):
            raise ValueError(
                f"{path.name} must contain a YAML mapping."
            )

        missing = [
            field for field in REQUIRED_FIELDS
            if field not in data
        ]

        if missing:
            raise ValueError(
                f"{path.name} is missing required fields: "
                + ", ".join(missing)
            )

        sop_id = str(data["sop_id"]).strip()
        title = str(data["title"]).strip()
        scenario = str(data["scenario"]).strip().lower()
        when_to_use = str(data["when_to_use"]).strip()
        steps = data["steps"]
        source = data["source"]

        if not sop_id or not title or not scenario or not when_to_use:
            raise ValueError(
                f"{path.name} has an empty required text field."
            )

        if scenario in {"normal", "unknown", "none", "null"}:
            raise ValueError(
                f"{path.name} has a non-retrievable scenario: {scenario}"
            )

        if sop_id in seen_ids:
            raise ValueError(
                f"Duplicate sop_id found: {sop_id}"
            )

        if not isinstance(steps, list) or not steps:
            raise ValueError(
                f"{path.name}: steps must be a non-empty list."
            )

        if not all(
            isinstance(step, str) and step.strip()
            for step in steps
        ):
            raise ValueError(
                f"{path.name}: every step must be a non-empty string."
            )

        if not isinstance(source, list) or not source:
            raise ValueError(
                f"{path.name}: source must be a non-empty list."
            )

        if not all(
            isinstance(item, str) and item.strip()
            for item in source
        ):
            raise ValueError(
                f"{path.name}: every source entry must be a non-empty string."
            )

        raw_text = path.read_text(encoding="utf-8")
        cited_ids = set(REFERENCE_PATTERN.findall(raw_text))
        missing_refs = sorted(cited_ids - reference_ids)

        if missing_refs:
            raise ValueError(
                f"{path.name} cites references absent from "
                "references.yaml: "
                + ", ".join(missing_refs)
            )

        retrieval_text = "\n".join([
            f"Scenario: {scenario}",
            f"Title: {title}",
            f"When to use: {when_to_use}",
        ])

        documents.append({
            "sop_id": sop_id,
            "title": title,
            "scenario": scenario,
            "when_to_use": when_to_use,
            "steps": steps,
            "safety_note": data["safety_note"],
            "source": source,
            "filename": path.name,
            "retrieval_text": retrieval_text,
            "file_sha256": hashlib.sha256(
                raw_text.encode("utf-8")
            ).hexdigest(),
        })

        seen_ids.add(sop_id)

    return documents


def build_index(documents, model_name=MODEL_NAME):
    model = SentenceTransformer(model_name)

    texts = [
        item["retrieval_text"]
        for item in documents
    ]

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    if vectors.ndim != 2 or vectors.shape[0] != len(documents):
        raise ValueError(
            "Embedding output does not match the SOP document count."
        )

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index, vectors.shape[1]


def write_outputs(
    index,
    documents,
    dimension,
    output_dir,
    model_name,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    index_path = output_dir / "sop_faiss.index"
    metadata_path = output_dir / "sop_metadata.json"
    manifest_path = output_dir / "index_manifest.json"

    temp_index = output_dir / "sop_faiss.index.tmp"
    temp_metadata = output_dir / "sop_metadata.json.tmp"
    temp_manifest = output_dir / "index_manifest.json.tmp"

    faiss.write_index(
        index,
        str(temp_index),
    )

    metadata = {
        "metadata_version": 1,
        "embedding_model": model_name,
        "similarity": (
            "cosine_similarity_via_normalized_inner_product"
        ),
        "documents": [
            {
                "vector_id": i,
                **document,
            }
            for i, document in enumerate(documents)
        ],
    }

    temp_metadata.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = {
        "index_file": index_path.name,
        "metadata_file": metadata_path.name,
        "embedding_model": model_name,
        "index_type": "IndexFlatIP",
        "similarity": (
            "cosine_similarity_via_normalized_inner_product"
        ),
        "vector_dimension": dimension,
        "document_count": len(documents),
        "sop_ids": [
            item["sop_id"]
            for item in documents
        ],
        "scenarios": sorted({
            item["scenario"]
            for item in documents
        }),
        "acceptance_threshold": None,
        "note": (
            "Retrieval candidates only. Similarity does not confirm "
            "equipment applicability or authorize execution of SOP steps."
        ),
    }

    temp_manifest.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temp_index.replace(index_path)
    temp_metadata.replace(metadata_path)
    temp_manifest.replace(manifest_path)

    return (
        index_path,
        metadata_path,
        manifest_path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from the current SOP YAML files."
    )

    parser.add_argument(
        "--kb-dir",
        default=None,
        help="Folder containing references.yaml and sops/.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder (default: <kb-dir>/faiss_index).",
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"SentenceTransformer model (default: {MODEL_NAME}).",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent

    kb_dir = find_knowledge_base(
        script_dir,
        args.kb_dir,
    )

    sops_dir = kb_dir / "sops"
    references_path = kb_dir / "references.yaml"

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else kb_dir / "faiss_index"
    )

    reference_ids = load_reference_ids(
        references_path
    )

    documents = load_sops(
        sops_dir,
        reference_ids,
    )

    index, dimension = build_index(
        documents,
        args.model,
    )

    paths = write_outputs(
        index,
        documents,
        dimension,
        output_dir,
        args.model,
    )

    print("\nFAISS index built successfully.")
    print(f"Knowledge base: {kb_dir}")
    print(f"SOP documents indexed: {len(documents)}")

    print(
        "Scenarios: "
        + ", ".join(sorted({
            item["scenario"]
            for item in documents
        }))
    )

    print(f"Vector dimension: {dimension}")
    print(f"Index: {paths[0]}")
    print(f"Metadata: {paths[1]}")
    print(f"Manifest: {paths[2]}")

    print("\nNo similarity threshold was applied.")
    print("No equipment applicability was inferred or confirmed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
