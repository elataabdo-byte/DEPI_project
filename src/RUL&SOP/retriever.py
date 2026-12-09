import json
from pathlib import Path

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


DEFAULT_INDEX_DIR = (
    Path(__file__).resolve().parent
    / "knowledge_base"
    / "knowledge_basee"
    / "faiss_index"
)


def load_retriever(index_dir=DEFAULT_INDEX_DIR):
    index_dir = Path(index_dir)

    index_path = index_dir / "sop_faiss.index"
    metadata_path = index_dir / "sop_metadata.json"
    coverage_path = index_dir.parent / "coverage_gaps.yaml"

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    if not coverage_path.exists():
        raise FileNotFoundError(f"Coverage file not found: {coverage_path}")

    index = faiss.read_index(str(index_path))

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    with open(coverage_path, "r", encoding="utf-8") as file:
        coverage = yaml.safe_load(file) or {}

    documents = metadata.get("documents", [])
    model_name = metadata.get("embedding_model")

    if not documents:
        raise ValueError("No SOP documents found in metadata.")

    if index.ntotal != len(documents):
        raise ValueError(
            f"Index contains {index.ntotal} vectors "
            f"but metadata contains {len(documents)} documents."
        )

    if not model_name:
        raise ValueError("Embedding model is missing from metadata.")

    vector_ids = [doc.get("vector_id") for doc in documents]

    if sorted(vector_ids) != list(range(len(documents))):
        raise ValueError("Metadata vector IDs do not match index positions.")

    known_scenarios = {
        str(s).strip().lower()
        for s in coverage.get("known_scenarios", [])
        if s is not None
    }

    if not known_scenarios:
        raise ValueError("No known scenarios found in coverage_gaps.yaml.")

    model = SentenceTransformer(model_name)

    if model.get_embedding_dimension() != index.d:
        raise ValueError("Embedding dimension does not match FAISS index.")

    return {
        "index": index,
        "documents": documents,
        "model": model,
        "model_name": model_name,
        "known_scenarios": known_scenarios
    }


def retrieve_candidates(
    scenario,
    context=None,
    top_k=3,
    retriever=None
):
    if retriever is None:
        retriever = load_retriever()

    if not isinstance(scenario, str) or not scenario.strip():
        return {
            "retrieval_status": "scenario_unidentified",
            "candidates": []
        }

    scenario = scenario.strip().lower()

    if scenario in {"normal", "unknown", "none", "null", "nan"}:
        return {
            "retrieval_status": "scenario_unidentified",
            "candidates": []
        }

    if scenario not in retriever["known_scenarios"]:
        return {
            "retrieval_status": "scenario_unidentified",
            "candidates": []
        }

    documents = retriever["documents"]

    indexed_scenarios = {
        doc["scenario"].strip().lower()
        for doc in documents
        if doc.get("scenario")
    }

    if scenario not in indexed_scenarios:
        return {
            "retrieval_status": "no_suitable_sop",
            "query_scenario": scenario,
            "candidates": [],
            "decision_note": (
                "Known scenario, but no SOP is available "
                "in the knowledge base."
            )
        }

    query_text = f"Scenario: {scenario}"

    if context:
        query_text += f"\nContext: {context}"

    query_vector = retriever["model"].encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    top_k = max(1, min(int(top_k), retriever["index"].ntotal))

    scores, indices = retriever["index"].search(
        query_vector,
        top_k
    )

    candidates = []

    for score, vector_id in zip(scores[0], indices[0]):
        if vector_id < 0:
            continue

        doc = documents[vector_id]

        candidates.append({
            "vector_id": doc["vector_id"],
            "sop_id": doc["sop_id"],
            "title": doc["title"],
            "scenario": doc["scenario"],
            "scenario_match": (
                doc["scenario"].strip().lower() == scenario
            ),
            "similarity_score": float(score),
            "when_to_use": doc["when_to_use"],
            "steps": doc["steps"],
            "safety_note": doc["safety_note"],
            "source": doc["source"],
            "filename": doc["filename"]
        })

    return {
        "retrieval_status": (
            "candidates_returned" if candidates else "no_candidates"
        ),
        "query_scenario": scenario,
        "candidates": candidates,
        "decision_note": (
            "Similarity scores are uncalibrated. "
            "No equipment applicability or execution approval is inferred."
        )
    }
