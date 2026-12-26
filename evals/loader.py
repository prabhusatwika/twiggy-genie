"""Read-only intent loader reading intents.json directly from the source ZIP."""

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INTENTS_ARCHIVE_MEMBER = "twiggy_genie_v1/intents.json"
DEFAULT_ZIP_PATH = Path("data/source/1797832421911-twiggy_genie_v1.zip")
MIN_EVAL_INTENTS = 25


@dataclass(frozen=True)
class EvalIntent:
    """Validated evaluation scenario loaded from intents.json."""

    id: int
    profile: dict[str, Any]
    text: str
    expect: dict[str, Any]


def load_intents(
    zip_path: str | Path = DEFAULT_ZIP_PATH,
    *,
    limit: int | None = None,
    ids: list[int] | None = None,
    enforce_min_count: bool = True,
) -> list[EvalIntent]:
    """Load and validate evaluation intents from the read-only source ZIP."""
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as zf:
        raw_items = json.loads(zf.read(INTENTS_ARCHIVE_MEMBER))

    if not isinstance(raw_items, list) or len(raw_items) != 40:
        raise ValueError(
            f"Expected 40 intents in {INTENTS_ARCHIVE_MEMBER}, found {len(raw_items) if isinstance(raw_items, list) else type(raw_items)}."
        )

    parsed: list[EvalIntent] = []
    seen_ids: set[int] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            raise ValueError("Each intent entry must be a JSON object.")
        intent_id = item.get("id")
        profile = item.get("profile")
        text = item.get("text")
        expect = item.get("expect")
        if not isinstance(intent_id, int) or intent_id in seen_ids:
            raise ValueError(f"Invalid or duplicate intent id: {intent_id!r}")
        if not isinstance(profile, dict) or not profile.get("diet") or not profile.get("city"):
            raise ValueError(f"Intent {intent_id} missing valid profile.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Intent {intent_id} missing non-empty text.")
        if not isinstance(expect, dict) or not expect:
            raise ValueError(f"Intent {intent_id} missing expect rules.")
        seen_ids.add(intent_id)
        parsed.append(
            EvalIntent(
                id=intent_id,
                profile=dict(profile),
                text=text.strip(),
                expect=dict(expect),
            )
        )

    if ids:
        wanted = set(ids)
        selected = [it for it in parsed if it.id in wanted]
        missing = wanted - {it.id for it in selected}
        if missing:
            raise ValueError(f"Requested intent IDs not found: {sorted(missing)}")
    else:
        selected = parsed

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive.")
        selected = selected[:limit]

    if enforce_min_count and len(selected) < MIN_EVAL_INTENTS:
        raise ValueError(
            f"Evaluation requires at least {MIN_EVAL_INTENTS} intents, got {len(selected)}."
        )

    return selected
