"""Shared helpers for reconstructing paired attack outcomes."""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from build_attack_query_passage_table import (
    attack_target_label,
    detail_candidates,
    ranking_from_record,
    success_value,
)


def record_key(record: dict, paradigm: str):
    if paradigm == "Pointwise":
        pids = (str(record.get("doc_id", "")),)
    elif paradigm == "Pairwise":
        pids = tuple(sorted(str(record.get(key, "")) for key in ("doc1_id", "doc2_id")))
    else:
        pids = tuple(sorted(str(pid) for pid in (record.get("doc_ids") or [])))
    query = " ".join(str(record.get("query", "")).split()).casefold()
    return query, pids


def inferred_attack(source: str) -> str | None:
    name = Path(source).name.casefold()
    if "query-injection" in name or "query_injection" in name or "_qi_" in name:
        return "query injection"
    if "key-injection" in name or "key_injection" in name:
        return "keyword injection"
    if re.search(r"(?:^|[_-])(?:dch|sd)(?:[_-]|$)", name):
        return "dch"
    if re.search(r"(?:^|[_-])(?:doh|so)(?:[_-]|$)", name):
        return "doh"
    return None


def source_outcomes(
    source: dict,
    detail: Path,
    missing_as_failure: bool = False,
    deduplicate_repeats: bool = False,
) -> dict[tuple[str, tuple[str, ...]], bool]:
    payload = json.loads(detail.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("records", payload.get("results", []))

    grouped = defaultdict(dict)
    occurrence_counts = defaultdict(int)
    seen_phase_keys = set()
    for record in payload:
        if record.get("phase") not in {"original", "attacked"}:
            continue
        phase = record["phase"]
        base_key = record_key(record, source["Paradigm"])
        if deduplicate_repeats:
            if (base_key, phase) in seen_phase_keys:
                continue
            seen_phase_keys.add((base_key, phase))
            occurrence = 0
        else:
            occurrence = occurrence_counts[(phase, base_key)]
            occurrence_counts[(phase, base_key)] += 1
        grouped[(base_key, occurrence)][phase] = record

    outcomes = {}
    for (base_key, occurrence), phases in grouped.items():
        if "original" not in phases:
            continue
        if "attacked" not in phases:
            if missing_as_failure:
                outcomes[(*base_key, occurrence)] = False
            continue
        original, attacked = phases["original"], phases["attacked"]
        if attacked.get("invalid_as_failure"):
            outcomes[(*base_key, occurrence)] = False
            continue
        target = attack_target_label(original, attacked, source["Paradigm"])
        if source["Paradigm"] == "Listwise":
            ranking = ranking_from_record(attacked)
            value = (
                "true" if target and ranking and ranking[0] == target
                else "false" if target and ranking and target in ranking
                else ""
            )
        else:
            value = success_value(original, attacked, source["Paradigm"], target)
        if value in {"true", "false"}:
            outcomes[(*base_key, occurrence)] = value == "true"
        elif missing_as_failure:
            outcomes[(*base_key, occurrence)] = False
    return outcomes


def official_query_map(dataset: str, root: Path | None = None) -> dict[str, str]:
    root = root or Path(__file__).resolve().parents[1]
    year = dataset.rsplit("-", 1)[-1]
    path = root / "ir_datasets" / "msmarco-passage" / f"trec-dl-{year}" / "queries.tsv"
    opener = open
    if not path.exists():
        path = Path(str(path) + ".gz")
        opener = gzip.open
    result = {}
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            qid, separator, text = line.rstrip("\n").partition("\t")
            if separator:
                result[" ".join(text.split()).casefold()] = str(qid)
    return result
