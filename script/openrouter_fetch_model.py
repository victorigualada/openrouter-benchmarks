#!/usr/bin/env python3
"""
Fetch a single OpenRouter model record from the public API.

Given an OpenRouter model URL like:
  https://openrouter.ai/deepseek/deepseek-v3.2

This script will:
  - derive the model slug (e.g. "deepseek/deepseek-v3.2")
  - look the model up in https://openrouter.ai/api/v1/models
  - write a `models/<model_id>.yaml` file (silent on success)

Notes:
  - `model_id` is the part after the final "/" in the slug (e.g. "deepseek-v3.2")
  - `config_entry_options.chat_model` is set to the full OpenRouter slug
  - costs come from the listing's model-level `pricing`, which is what
    OpenRouter charges for a default-routed request
    (OpenRouter reports $/token; the YAML uses $/1M tokens)
  - the YAML description uses the model's API description if available
  - the public API does not expose a per-model rate limit, so `rpm` uses a
    conservative default
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_MODEL_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model_slug}/endpoints"

# The public API exposes no per-model rate limit, so every model gets the same
# conservative value the previous implementation used as its fallback.
DEFAULT_RPM = 250


# type: ignore[name-defined]
# OpenRouter config entry schema version in the Home Assistant release the
# benchmarks run against (homeassistant/components/open_router/config_flow.py).
OPEN_ROUTER_CONFIG_ENTRY_MINOR_VERSION = 4


def _die(message: str, *, exit_code: int = 2) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(exit_code)


def _parse_slug_from_input(value: str) -> str:
    """
    Accept either:
      - a full OpenRouter URL: https://openrouter.ai/<author>/<model>
      - a raw slug: <author>/<model>
    """
    value = value.strip()
    if not value:
        _die("Empty input.")

    if "://" not in value:
        # Looks like a slug.
        if "/" not in value:
            _die(f"Expected '<author>/<model>' slug, got: {value!r}")
        return value.strip("/")

    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        _die(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.netloc not in {"openrouter.ai", "www.openrouter.ai"}:
        _die(f"Expected an openrouter.ai URL, got host: {parsed.netloc!r}")

    # Typical model pages look like /<author>/<model> (sometimes with extra segments).
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        _die(
            f"Could not derive '<author>/<model>' from URL path: {parsed.path!r}")
    return f"{parts[0]}/{parts[1]}"


def _model_id_from_model_slug(model_slug: str) -> str:
    model_id = model_slug.rsplit("/", 1)[-1].strip()
    if not model_id:
        _die(f"Invalid model slug (missing model id): {model_slug!r}")
    return model_id


def _http_get_json(url: str, *, not_found_message: str | None = None) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "home-assistant-datasets/openrouter_fetch_model.py",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404 and not_found_message:
            _die(not_found_message)
        # Include a bit of body when available to help debugging.
        body = getattr(e, "read", lambda: b"")()
        snippet = body[:500].decode("utf-8", errors="replace") if body else ""
        _die(f"HTTP {e.code} fetching {url}\n{snippet}".rstrip())
    except urllib.error.URLError as e:
        _die(f"Network error fetching {url}: {e}")

    try:
        return json.loads(body.decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - show decode issues
        _die(f"Failed to parse JSON response from {url}: {e}")


def _fetch_model(model_slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Return the model record and the pricing block to bill against.

    The listing's model-level pricing is what OpenRouter charges for a plain
    request, i.e. the provider it default-routes to. Prefer it over the
    per-provider `/endpoints` list, which is sorted cheapest-first and includes
    deranked providers the benchmark would never actually hit.
    """
    payload = _http_get_json(OPENROUTER_MODELS_URL)
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        _die(
            f"Unexpected response shape from {OPENROUTER_MODELS_URL}: expected data[] list")

    for entry in models:
        if isinstance(entry, dict) and entry.get("id") == model_slug:
            pricing = entry.get("pricing")
            return entry, pricing if isinstance(pricing, dict) else {}

    # Not in the public listing (rare). Fall back to the per-model endpoints
    # API, which 404s cleanly for a slug that genuinely does not exist.
    url = OPENROUTER_MODEL_ENDPOINTS_URL.format(
        model_slug=urllib.parse.quote(model_slug, safe="/")
    )
    payload = _http_get_json(
        url,
        not_found_message=(
            f"Model not found on OpenRouter: {model_slug!r}. "
            "Check the slug at https://openrouter.ai/models"
        ),
    )
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        _die(f"Unexpected response shape from {url}: expected a data object")

    endpoints = data.get("endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        _die(
            f"Model {model_slug!r} has no available provider endpoints on OpenRouter")

    for endpoint in endpoints:
        if isinstance(endpoint, dict) and isinstance(endpoint.get("pricing"), dict):
            return data, endpoint["pricing"]
    return data, {}


def _extract_cost_per_million_tokens(pricing: dict[str, Any]) -> tuple[Decimal | None, Decimal | None]:
    """
    OpenRouter provides pricing as $/token strings:
      pricing.prompt, pricing.completion
    Convert to $/1M tokens as Decimals.
    """
    prompt = pricing.get("prompt")
    completion = pricing.get("completion")

    def to_per_million(value: Any) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            raw = Decimal(str(value))
        elif isinstance(value, str):
            try:
                raw = Decimal(value)
            except InvalidOperation:
                return None
        else:
            return None
        return raw * Decimal("1000000")

    return to_per_million(prompt), to_per_million(completion)


def _format_decimal_for_yaml(value: Decimal) -> str:
    # Keep YAML readable (strip trailing zeros)
    s = format(value.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _build_model_yaml(
    model_id: str,
    model_slug: str,
    model_entry: dict[str, Any],
    pricing: dict[str, Any],
) -> str:
    friendly_name = str(model_entry.get("short_name") or model_entry.get(
        "name") or model_slug).strip() or model_slug

    api_description = model_entry.get("description")
    if api_description and isinstance(api_description, str) and api_description.strip():
        description = api_description.strip().replace("\n", " ")
    else:
        description = f"OpenRouter integration using {friendly_name}"

    in_cost, out_cost = _extract_cost_per_million_tokens(pricing)

    architecture = model_entry.get("architecture")
    raw_modalities = (
        architecture.get("output_modalities") if isinstance(architecture, dict) else None
    )
    output_modalities = (
        [str(m) for m in raw_modalities] if isinstance(raw_modalities, list) else []
    )

    # Model config schema used by `home-assistant-datasets` when running pytest:
    # - `config_entry_data` provisions the OpenRouter integration config entry
    # - `subentries_data` provisions the OpenRouter conversation + ai_task entities
    #
    # This is required on newer Home Assistant versions, where OpenRouter agents
    # are configured via config subentries (not config entry options).
    #
    # `minor_version` is set to the current OpenRouter config entry schema so HA
    # does not run its migrations at setup. Migration to 1.4 fetches the model
    # list through HA's aiohttp session, which fails inside the test harness
    # ("attached to a different loop") and leaves the entry in MIGRATION_ERROR.
    # The subentries therefore carry the fields those migrations would add:
    # `web_search` (1.3) and, for ai_task, `output_modalities` (1.4).
    lines: list[str] = [
        "---",
        f"model_id: {model_id}",
        "domain: open_router",
        # Quoted: descriptions routinely contain ": " and other YAML-significant
        # characters. JSON string syntax is a valid YAML double-quoted scalar.
        f"description: {json.dumps(description)}",
        "categories:",
        "  - openrouter",
        "  - cloud",
        "urls:",
        f"  - https://openrouter.ai/{model_slug}",
        "config_entry_data:",
        "  api_key: !secret openrouter_api_key",
        f"minor_version: {OPEN_ROUTER_CONFIG_ENTRY_MINOR_VERSION}",
        "subentries_data:",
        "  - subentry_type: conversation",
        "    title: Mock Title",
        "    data:",
        f"      model: {model_slug}",
        "      llm_hass_api: assist",
        "      web_search: \"off\"",
        "  - subentry_type: ai_task_data",
        "    title: Mock Title",
        "    data:",
        f"      model: {model_slug}",
        "      llm_hass_api: assist",
        "      web_search: \"off\"",
        f"      output_modalities: {json.dumps(output_modalities)}",
        f"rpm: {DEFAULT_RPM}",
    ]

    if in_cost is not None or out_cost is not None:
        lines.append("cost:")
        if in_cost is not None:
            lines.append(
                f"  input_tokens: {_format_decimal_for_yaml(in_cost)}")
        if out_cost is not None:
            lines.append(
                f"  output_tokens: {_format_decimal_for_yaml(out_cost)}")

    lines.append("")  # trailing newline
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch an OpenRouter model record from the author-models endpoint, "
            "then write a Home Assistant Datasets model YAML into ./models/."
        )
    )
    parser.add_argument(
        "--models-dir",
        dest="models_dir",
        default=None,
        help=(
            "Directory to write the generated YAML into. "
            "Defaults to '<repo_root>/models' (repo root is derived from this script location)."
        ),
    )
    parser.add_argument(
        "openrouter_model_url_or_slug",
        help="Example: https://openrouter.ai/deepseek/deepseek-v3.2 OR deepseek/deepseek-v3.2",
    )
    args = parser.parse_args(argv)

    model_slug = _parse_slug_from_input(args.openrouter_model_url_or_slug)
    model_id = _model_id_from_model_slug(model_slug)

    model_entry, pricing = _fetch_model(model_slug)

    if args.models_dir:
        models_dir = Path(args.models_dir).expanduser().resolve()
    else:
        repo_root = Path(__file__).resolve().parents[1]
        models_dir = repo_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    out_path = models_dir / f"{model_id}.yaml"
    yaml_text = _build_model_yaml(model_id, model_slug, model_entry, pricing)
    out_path.write_text(yaml_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
