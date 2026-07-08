from __future__ import annotations

from typing import Any


def normalize_sentences(sentences: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for sentence in sentences or []:
        text = str(sentence.get("text") or "").strip()
        if not text:
            continue
        row = {
            "text": text,
            "start": int(sentence.get("start", sentence.get("start_ms", 0)) or 0),
            "end": int(sentence.get("end", sentence.get("end_ms", 0)) or 0),
        }
        if sentence.get("spk") is not None:
            row["spk"] = int(sentence["spk"])
        normalized.append(row)
    return normalized


def aggregate_text(sentences: list[dict[str, Any]], partial: str = "") -> str:
    parts = [sentence["text"] for sentence in sentences if sentence.get("text")]
    if partial.strip():
        parts.append(partial.strip())
    return " ".join(parts).strip()


def build_started_event(mode: str) -> dict[str, Any]:
    return {"event": "started", "mode": mode}


def build_mode_set_event(mode: str) -> dict[str, Any]:
    return {"event": "mode_set", "mode": mode}


def build_stopped_event(mode: str) -> dict[str, Any]:
    return {"event": "stopped", "mode": mode, "finished": True}


def build_error_event(message: str, code: str = "runtime_error") -> dict[str, Any]:
    return {
        "event": "error",
        "error_code": code,
        "message": str(message or "").strip() or "unknown error",
    }


def build_result_payload(
    *,
    sentences: list[dict[str, Any]] | None,
    partial: str,
    partial_start_ms: int,
    duration_ms: int,
    is_final: bool,
    transport: str,
    mode: str,
) -> dict[str, Any]:
    normalized = normalize_sentences(sentences)
    partial_text = "" if is_final else str(partial or "").strip()
    return {
        "event": "result",
        "transport": transport,
        "mode": mode,
        "message_type": "final" if is_final else "partial",
        "is_final": is_final,
        "finished": is_final,
        "duration_ms": int(duration_ms or 0),
        "partial": partial_text,
        "partial_start_ms": 0 if is_final else int(partial_start_ms or 0),
        "text": aggregate_text(normalized, partial_text),
        "sentences": normalized,
        "segments": normalized,
    }
