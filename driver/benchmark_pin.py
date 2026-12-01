"""Check trusted local inventory metadata without querying a daemon or model."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path


def verify_local_baseline(observed: Mapping[str, object]) -> None:
    """Raise on mismatch; never fetch a tag or silently substitute a model.

    A future caller must obtain the model facts from the trusted local
    Ollama inventory and supply the actual routing policy (not model text).
    This function does not establish the origin of its input by itself.
    """
    pin = json.loads(Path(__file__).with_name("benchmark_pin.json").read_text(encoding="utf-8"))
    if (pin["schema"] != 1 or pin["on_digest_mismatch"] != "refuse"
            or pin["cloud_fallback"] is not False or pin["origin"] != "local"):
        raise ValueError("invalid benchmark pin routing policy")
    for field in ("backend", "ollama_version", "model", "quantization", "origin"):
        if observed.get(field) != pin[field]:
            raise ValueError(f"local baseline {field} mismatch")
    if observed.get("cloud_fallback") is not False:
        raise ValueError("cloud fallback must be explicitly disabled")

    expected = pin["digest"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", expected):
        raise ValueError("invalid full benchmark digest")
    actual = observed.get("digest")
    if not isinstance(actual, str) or actual.removeprefix("sha256:") != expected.removeprefix("sha256:"):
        raise ValueError("local baseline digest mismatch; refusing run")
