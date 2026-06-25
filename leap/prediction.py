from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LABELS = ["support", "partial_support", "not_support"]
ROLES = ["entitlement", "notice", "documentation", "causality", "schedule_impact", "responsibility"]


KEYWORDS = {
    "entitlement": ["design change", "variation", "late drawing", "owner", "site condition", "extension"],
    "notice": ["notice", "letter", "application", "submitted", "correspondence", "timely"],
    "documentation": ["minutes", "record", "supervision", "schedule update", "document", "evidence"],
    "causality": ["caused", "linked", "because", "impact", "resulted", "delay event"],
    "schedule_impact": ["critical path", "completion", "milestone", "progress plan", "delay days", "schedule"],
    "responsibility": ["responsibility", "contractor", "owner", "mixed", "fault", "liability"],
}


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.maximum(scores, 0.0001)
    return scores / scores.sum()


def role_signals(text: str) -> dict[str, float]:
    lower = text.lower()
    signals = {}
    for role, words in KEYWORDS.items():
        hits = sum(1 for word in words if word in lower)
        signals[role] = min(1.0, hits / max(2, len(words) * 0.45))
    return signals


def view_scores(case_facts: str) -> dict[str, dict[str, float]]:
    s = role_signals(case_facts)
    weak_terms = ["lack", "insufficient", "unclear", "rejected", "contractor-related", "no notice"]
    mixed_terms = ["partly", "partial", "mixed", "incomplete", "not fully", "both"]
    strong_terms = ["timely", "sufficient", "critical path", "owner-related", "confirmed"]
    text = case_facts.lower()
    weak = any(term in text for term in weak_terms)
    mixed = any(term in text for term in mixed_terms)
    strong = any(term in text for term in strong_terms)

    base_strength = 0.22 * s["entitlement"] + 0.16 * s["notice"] + 0.17 * s["documentation"] + 0.18 * s["causality"] + 0.17 * s["schedule_impact"] + 0.1 * s["responsibility"]
    legal_strength = 0.34 * s["entitlement"] + 0.34 * s["notice"] + 0.22 * s["documentation"] + 0.1 * s["responsibility"]
    engineering_strength = 0.35 * s["schedule_impact"] + 0.32 * s["causality"] + 0.2 * s["documentation"] + 0.13 * s["responsibility"]

    def make(strength: float, partial_bias: float) -> dict[str, float]:
        raw = np.array([
            strength + (0.18 if strong else 0.03),
            0.28 + partial_bias + (0.18 if mixed else 0.04) + abs(0.52 - strength) * 0.34,
            (1 - strength) * 0.38 + (0.22 if weak else 0.04),
        ])
        probs = normalize(raw)
        return {label: float(value) for label, value in zip(LABELS, probs)}

    return {
        "base": make(base_strength, 0.04),
        "legal": make(legal_strength, 0.02),
        "engineering": make(engineering_strength, 0.08),
    }


def retrieve_evidence(case_facts: str, evidence_repository: list[dict], top_k: int = 6) -> list[dict]:
    if not evidence_repository:
        return []
    docs = [item["text"] for item in evidence_repository]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    matrix = vectorizer.fit_transform(docs + [case_facts])
    sim = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = np.argsort(-sim)[:top_k]
    results = []
    for idx in ranked:
        item = dict(evidence_repository[int(idx)])
        item["similarity"] = float(sim[int(idx)])
        item["pre_decision_only"] = True
        results.append(item)
    return results


def fuse_prediction(case_facts: str, weights: dict[str, float], threshold: float, evidence_repository: list[dict]) -> dict:
    views = view_scores(case_facts)
    fused = {label: 0.0 for label in LABELS}
    weight_sum = sum(float(weights.get(view, 0.0)) for view in views) or 1.0
    normalized_weights = {view: float(weights.get(view, 0.0)) / weight_sum for view in views}
    for view, scores in views.items():
        for label in LABELS:
            fused[label] += normalized_weights[view] * scores[label]
    pred_label = max(fused, key=fused.get)
    confidence = float(fused[pred_label])
    evidence = retrieve_evidence(case_facts, evidence_repository)
    triage = "preliminary_screening" if confidence >= threshold else "expert_review"
    return {
        "case_facts": case_facts,
        "label_scores": fused,
        "pred_label": pred_label,
        "confidence": confidence,
        "triage_decision": triage,
        "weights": normalized_weights,
        "threshold": threshold,
        "views": views,
        "evidence_blocks": evidence,
        "policy": "global weights and threshold only; no case-level dynamic weighting",
    }
