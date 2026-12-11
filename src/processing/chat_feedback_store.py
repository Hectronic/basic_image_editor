"""
Basic Image Editor - Local Chat Interaction Logger & User Rating Store for Fine-Tuning
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Stores every local chat turn (sanitized photo state, user prompt, structured V2 JSON
response, model name, latency) and user quality ratings (👍 +1 / 👎 -1 + optional note)
in a gitignored local JSONL file (`training/data/user_feedback.jsonl`) with zero external
telemetry, zero image pixels, and zero absolute file paths.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid
from typing import Any

from src.processing.llm_chat_agent import (
    ADJUSTMENT_BOUNDS,
    REPO_ROOT,
    build_system_prompt,
    empty_geometry,
)

DEFAULT_FEEDBACK_LOG_PATH = os.path.join(REPO_ROOT, "training", "data", "user_feedback.jsonl")
DEFAULT_PREFERENCES_LOG_PATH = os.path.join(REPO_ROOT, "training", "data", "user_preferences.jsonl")
DEFAULT_PREFERENCE_THUMBS_DIR = os.path.join(REPO_ROOT, "training", "data", "preference_thumbs")

SANITIZED_STATE_KEYS = (
    "active_preset",
    "preset_intensity",
    "ev",
    "shadows",
    "highlights",
    "wb_temp",
    "denoise",
    "sharpen",
    "clarity",
    "dehaze",
    "vibrance",
    "straighten_angle",
    "brightness",
    "contrast",
    "saturation",
    "iso",
    "scene_type",
    "recommended_preset",
)

_STORE_LOCK = threading.Lock()


def sanitize_photo_state(state: dict | None) -> dict[str, Any]:
    """Extracts only safe numeric/categorical reveal parameters (zero file paths or PII)."""
    src = state if isinstance(state, dict) else {}
    clean: dict[str, Any] = {}
    for key in SANITIZED_STATE_KEYS:
        if key in src:
            val = src[key]
            if isinstance(val, float):
                clean[key] = round(val, 4)
            elif isinstance(val, (int, str, bool)) or val is None:
                clean[key] = val
    return clean


def canonicalize_assistant_response(result: dict | None) -> dict[str, Any]:
    """
    Normalizes any agent command dict into the canonical V2 JSON schema (exact 7 top-level keys,
    all 13 adjustment keys, all 5 geometry keys), mapping V1 legacy actions into `geometry`.
    """
    res = result if isinstance(result, dict) else {}
    raw_action = str(res.get("action") or "update").lower()

    geom = empty_geometry()
    if isinstance(res.get("geometry"), dict):
        for k in geom:
            if k in res["geometry"]:
                geom[k] = res["geometry"][k]

    # Map legacy V1 actions into canonical V2 geometry + action='update'
    action = raw_action
    if raw_action == "smart_crop_1x1":
        action = "update"
        if geom["crop_aspect"] is None and geom["crop_box"] is None:
            geom["crop_aspect"] = "1:1"
    elif raw_action == "auto_straighten":
        action = "update"
        geom["auto_straighten"] = True

    raw_adj = res.get("adjustments") if isinstance(res.get("adjustments"), dict) else {}
    adj: dict[str, float | None] = {}
    for k in ADJUSTMENT_BOUNDS:
        val = raw_adj.get(k)
        adj[k] = round(float(val), 2) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    p_int = res.get("preset_intensity")
    preset_intensity = (
        round(float(p_int), 2) if isinstance(p_int, (int, float)) and not isinstance(p_int, bool) else None
    )

    save_as = res.get("save_preset_as")
    if not isinstance(save_as, str) or not save_as.strip():
        save_as = None
    else:
        save_as = save_as.strip()

    preset = res.get("preset")
    if not isinstance(preset, str) or not preset.strip():
        preset = None

    reply = str(res.get("reply") or "Ajustes aplicados.").strip()

    return {
        "reply": reply,
        "action": action,
        "preset": preset,
        "preset_intensity": preset_intensity,
        "adjustments": adj,
        "geometry": geom,
        "save_preset_as": save_as,
    }


def to_chatml_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Converts a persisted feedback interaction record into a strict ChatML V2 SFT training example."""
    if not isinstance(record, dict):
        return None
    user_msg = str(record.get("user_message") or "").strip()
    if not user_msg:
        return None
    assistant_obj = record.get("assistant_response")
    if not isinstance(assistant_obj, dict):
        return None

    canonical = canonicalize_assistant_response(assistant_obj)
    photo_state = sanitize_photo_state(record.get("photo_state"))

    messages: list[dict[str, str]] = [{"role": "system", "content": build_system_prompt(photo_state)}]
    history = record.get("history")
    if isinstance(history, list):
        for turn in history[-4:]:
            if (
                isinstance(turn, dict)
                and turn.get("role") in ("user", "assistant")
                and isinstance(turn.get("content"), str)
                and turn["content"].strip()
            ):
                messages.append({"role": turn["role"], "content": turn["content"].strip()})
    messages.append({"role": "user", "content": user_msg})
    messages.append({"role": "assistant", "content": json.dumps(canonical, ensure_ascii=False)})

    return {
        "messages": messages,
        "meta": {
            "source": "user_feedback",
            "interaction_id": record.get("id"),
            "rating": record.get("rating"),
            "model_used": record.get("model_used"),
        },
    }


class ChatFeedbackStore:
    """Thread-safe local JSONL store for chat history and user quality ratings."""

    def __init__(self, log_path: str | Path | None = None):
        self._explicit_path = str(log_path) if log_path is not None else None

    @property
    def path(self) -> Path:
        return Path(self._explicit_path or DEFAULT_FEEDBACK_LOG_PATH)

    def _read_lines_unlocked(self) -> list[dict[str, Any]]:
        p = self.path
        if not p.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue
        return records

    def _write_all_atomic_unlocked(self, records: list[dict[str, Any]]) -> None:
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = p.with_suffix(p.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_path, p)

    def record_interaction(
        self,
        *,
        user_message: str,
        assistant_result: dict[str, Any],
        photo_state: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
        model_used: str | None = None,
        latency_ms: float | None = None,
        raw_json: str | None = None,
    ) -> str:
        """Persists a chat interaction locally immediately with rating=None and returns its unique ID."""
        now = datetime.now(timezone.utc).astimezone()
        interaction_id = f"{now.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"

        clean_history: list[dict[str, str]] = []
        if isinstance(history, list):
            for turn in history[-4:]:
                if (
                    isinstance(turn, dict)
                    and turn.get("role") in ("user", "assistant")
                    and isinstance(turn.get("content"), str)
                    and turn["content"].strip()
                ):
                    clean_history.append({"role": turn["role"], "content": turn["content"].strip()})

        res = assistant_result if isinstance(assistant_result, dict) else {}
        record = {
            "id": interaction_id,
            "timestamp": now.isoformat(timespec="seconds"),
            "model_used": str(model_used if model_used is not None else res.get("model_used") or ""),
            "latency_ms": (
                round(float(latency_ms), 1)
                if isinstance(latency_ms, (int, float))
                else (round(float(res["latency_ms"]), 1) if isinstance(res.get("latency_ms"), (int, float)) else None)
            ),
            "photo_state": sanitize_photo_state(photo_state),
            "history": clean_history,
            "user_message": str(user_message).strip(),
            "assistant_response": canonicalize_assistant_response(res),
            "raw_json": str(raw_json if raw_json is not None else res.get("raw_json") or ""),
            "rating": None,
            "feedback_note": None,
            "rated_at": None,
        }

        with _STORE_LOCK:
            p = self.path
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return interaction_id

    def update_rating(
        self,
        interaction_id: str,
        rating: int | None,
        note: str | None = None,
    ) -> bool:
        """Atomically updates the user's rating (1 = 👍, -1 = 👎, None = clear) and optional note."""
        if rating not in (None, 1, -1):
            raise ValueError(f"rating debe ser 1, -1 o None (recibido: {rating!r})")
        if not interaction_id:
            return False

        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with _STORE_LOCK:
            records = self._read_lines_unlocked()
            found = False
            for rec in records:
                if rec.get("id") == interaction_id:
                    rec["rating"] = rating
                    if note is not None:
                        cleaned_note = note.strip()
                        rec["feedback_note"] = cleaned_note if cleaned_note else None
                    rec["rated_at"] = now_iso if rating is not None or note is not None else None
                    found = True
                    break
            if found:
                self._write_all_atomic_unlocked(records)
            return found

    def load_all(self) -> list[dict[str, Any]]:
        with _STORE_LOCK:
            return self._read_lines_unlocked()

    def get_record(self, interaction_id: str) -> dict[str, Any] | None:
        for rec in self.load_all():
            if rec.get("id") == interaction_id:
                return rec
        return None

    def get_stats(self) -> dict[str, int]:
        records = self.load_all()
        pos = sum(1 for r in records if r.get("rating") == 1)
        neg = sum(1 for r in records if r.get("rating") == -1)
        unrated = len(records) - pos - neg
        return {
            "total": len(records),
            "positive": pos,
            "negative": neg,
            "unrated": unrated,
        }

    def export_sft_examples(self, min_rating: int = 1) -> list[dict[str, Any]]:
        """Exports rated interactions (default rating >= 1) as strict ChatML V2 SFT records."""
        out: list[dict[str, Any]] = []
        for rec in self.load_all():
            r = rec.get("rating")
            if isinstance(r, int) and r >= min_rating:
                chatml = to_chatml_record(rec)
                if chatml is not None:
                    out.append(chatml)
        return out

    def export_negative_examples(self) -> list[dict[str, Any]]:
        """Returns negatively rated interactions (rating == -1) for human curation into hard-negatives."""
        return [rec for rec in self.load_all() if rec.get("rating") == -1]


class PreferenceDatasetStore:
    """
    Captures every real user develop decision — saved versions (`🔖 +Versión`),
    exports (`Ctrl+S`), and custom presets — paired with photometric visual telemetry
    AND an optional compact 384px RGB thumbnail (`training/data/preference_thumbs/`,
    gitignored) so both text LLMs (V2/V3) and future multimodal VLMs (e.g. Qwen2.5-VL)
    can learn the photographer's personal preset & tone preferences.
    """

    def __init__(
        self,
        log_path: str | Path | None = None,
        thumbs_dir: str | Path | None = None,
    ):
        self._explicit_path = str(log_path) if log_path is not None else None
        self._explicit_thumbs_dir = str(thumbs_dir) if thumbs_dir is not None else None

    @property
    def path(self) -> Path:
        return Path(self._explicit_path or DEFAULT_PREFERENCES_LOG_PATH)

    @property
    def thumbs_dir(self) -> Path:
        return Path(self._explicit_thumbs_dir or DEFAULT_PREFERENCE_THUMBS_DIR)

    def _save_vlm_thumbnail(self, pref_id: str, rgb_pil) -> str | None:
        if rgb_pil is None:
            return None
        try:
            from PIL import Image

            im = rgb_pil.convert("RGB")
            im.thumbnail((384, 384), Image.Resampling.LANCZOS)
            tdir = self.thumbs_dir
            tdir.mkdir(parents=True, exist_ok=True)
            out_path = tdir / f"{pref_id}.jpg"
            im.save(out_path, format="JPEG", quality=88, optimize=True)
            return f"preference_thumbs/{pref_id}.jpg"
        except Exception:
            return None

    def record_preference(
        self,
        *,
        event: str,
        recipe: dict[str, Any],
        analysis: dict[str, Any] | None = None,
        source_name: str = "",
        version_name: str = "",
        export_format: str = "",
        custom_preset_id: str = "",
        custom_preset_recipe: dict[str, Any] | None = None,
        preview_pil=None,
    ) -> str:
        """Persists a single user develop preference record (thread-safe JSONL + optional 384px thumb)."""
        now = datetime.now(timezone.utc).astimezone()
        pref_id = f"{now.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"

        an = analysis if isinstance(analysis, dict) else {}
        visual_analysis = {}
        for k in (
            "scene_type",
            "exposure_status",
            "recommended_preset",
            "alternative_preset",
            "mean_luma",
            "dynamic_range",
            "shadow_ratio",
            "highlight_ratio",
            "warmth",
            "mean_saturation",
            "sharpness_score",
            "iso",
        ):
            if k in an and an[k] is not None:
                v = an[k]
                visual_analysis[k] = round(float(v), 4) if isinstance(v, float) else v

        rec_dict = recipe if isinstance(recipe, dict) else {}
        clean_recipe = {
            "active_preset": str(rec_dict.get("active_preset") or "none"),
            "preset_intensity": round(float(rec_dict.get("preset_intensity", 1.0)), 4),
            "straighten_angle": round(float(rec_dict.get("straighten_angle", 0.0)), 3),
            "adjustments": {
                k: round(float(rec_dict[k]), 4)
                for k in ADJUSTMENT_BOUNDS
                if k in rec_dict and rec_dict[k] is not None
            },
            "geo_ops": list(rec_dict.get("geo_ops") or []),
        }

        thumb_rel = self._save_vlm_thumbnail(pref_id, preview_pil)
        entry = {
            "id": pref_id,
            "timestamp": now.isoformat(timespec="seconds"),
            "event": str(event or "version_saved"),
            "source_name": os.path.basename(source_name) if source_name else "",
            "version_name": str(version_name or ""),
            "export_format": str(export_format or ""),
            "custom_preset_id": str(custom_preset_id or ""),
            "custom_preset_recipe": dict(custom_preset_recipe) if isinstance(custom_preset_recipe, dict) else None,
            "visual_analysis": visual_analysis,
            "recipe": clean_recipe,
            "vlm_thumb": thumb_rel,
        }

        with _STORE_LOCK:
            p = self.path
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return pref_id

    def load_all(self) -> list[dict[str, Any]]:
        p = self.path
        if not p.exists():
            return []
        with _STORE_LOCK:
            out: list[dict[str, Any]] = []
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    continue
            return out

    def get_stats(self) -> dict[str, int]:
        rows = self.load_all()
        return {
            "total": len(rows),
            "exports": sum(1 for r in rows if r.get("event") == "exported"),
            "versions": sum(1 for r in rows if r.get("event") == "version_saved"),
            "custom_presets": sum(1 for r in rows if r.get("event") == "custom_preset"),
            "with_thumbs": sum(1 for r in rows if r.get("vlm_thumb")),
        }

    def export_sft_examples(self) -> list[dict[str, Any]]:
        """
        Converts recorded user preferences (using built-in studio presets) into valid
        ChatML V2 SFT training pairs grounded in the photo's visual analysis telemetry.
        """
        from src.processing.preset_engine import PRESET_DEFINITIONS, get_preset_metadata

        out: list[dict[str, Any]] = []
        for rec in self.load_all():
            recipe = rec.get("recipe") if isinstance(rec.get("recipe"), dict) else {}
            preset = str(recipe.get("active_preset") or "none")
            if preset not in PRESET_DEFINITIONS or preset == "none":
                continue
            va = rec.get("visual_analysis") if isinstance(rec.get("visual_analysis"), dict) else {}
            state = {
                "active_preset": "none",
                "preset_intensity": 1.0,
                "iso": va.get("iso"),
                "scene_type": va.get("scene_type", "Desconocida"),
                "recommended_preset": va.get("recommended_preset", preset),
                "analysis": va,
            }
            p_int = float(recipe.get("preset_intensity", 1.0))
            adj_raw = recipe.get("adjustments") if isinstance(recipe.get("adjustments"), dict) else {}
            adj = {k: None for k in ADJUSTMENT_BOUNDS}
            for k, (lo, hi) in ADJUSTMENT_BOUNDS.items():
                val = adj_raw.get(k)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    # Only record non-neutral adjustments
                    neutral = 1.0 if k in ("brightness", "contrast", "saturation") else 0.0
                    if abs(float(val) - neutral) > 1e-3:
                        adj[k] = round(max(lo, min(hi, float(val))), 2)

            p_name = get_preset_metadata(preset)["name"]
            payload = {
                "reply": f"Aplico {p_name} al {int(round(p_int * 100))}% según tu estilo guardado.",
                "action": "update",
                "preset": preset,
                "preset_intensity": round(max(0.0, min(1.0, p_int)), 2),
                "adjustments": adj,
                "geometry": empty_geometry(),
                "save_preset_as": None,
            }
            scene_tag = va.get("scene_type") or "esta escena"
            user_prompt = f"Aplica mi estilo preferido y el mejor preset para esta foto ({scene_tag})."
            out.append(
                {
                    "messages": [
                        {"role": "system", "content": build_system_prompt(state, user_message=user_prompt)},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    "meta": {
                        "source": "user_preference",
                        "pref_id": rec.get("id"),
                        "event": rec.get("event"),
                        "vlm_thumb": rec.get("vlm_thumb"),
                    },
                }
            )
        return out
