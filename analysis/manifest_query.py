"""Filter experiment artifacts using fields from their run manifests."""

import json
from functools import lru_cache
from pathlib import Path


def parse_queries(expressions: list[str]) -> list[tuple[str, str]]:
    queries: list[tuple[str, str]] = []
    for expression in expressions:
        key, separator, value = expression.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"invalid --query {expression!r}; expected KEY=VALUE")
        queries.append((key, value))
    return queries


def _manifest_values(value: object, key: str) -> list[object]:
    """Return values at a dotted path or at every recursively matching leaf."""
    parts = key.split(".")
    if len(parts) > 1:
        current = value
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                return []
            current = current[part]
        return [current]

    matches: list[object] = []
    if isinstance(value, dict):
        for field, item in value.items():
            if field == key:
                matches.append(item)
            matches.extend(_manifest_values(item, key))
    elif isinstance(value, list):
        for item in value:
            matches.extend(_manifest_values(item, key))
    return matches


def manifest_matches_queries(
    manifest: dict[str, object], queries: list[tuple[str, str]]
) -> bool:
    for key, expected in queries:
        values = _manifest_values(manifest, key)
        # Missing VAE_DTYPE in legacy manifests means the unchanged FP32 default.
        is_vae_dtype = key.split(".")[-1] == "VAE_DTYPE"
        if not values and is_vae_dtype:
            values = ["fp32"]
        if is_vae_dtype:
            matches = any(
                str(value).strip().casefold() == expected.strip().casefold()
                for value in values
            )
        else:
            matches = any(str(value) == expected for value in values)
        if not matches:
            return False
    return True


@lru_cache(maxsize=None)
def manifest_for_artifact(path: Path) -> dict[str, object] | None:
    """Load the closest ancestor run.json for an experiment artifact."""
    resolved = path.resolve()
    for directory in (resolved.parent, *resolved.parents):
        manifest_path = directory / "run.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return manifest if isinstance(manifest, dict) else None
    return None


def artifact_matches_queries(path: Path, queries: list[tuple[str, str]]) -> bool:
    if not queries:
        return True
    manifest = manifest_for_artifact(path)
    return manifest is not None and manifest_matches_queries(manifest, queries)
