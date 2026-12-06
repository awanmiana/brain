"""BrainOne - the single consolidated Brain model.

One model, one source: a dense decoder-only transformer sized in the
millions (11M / 30M / 33M presets), plus a verifier-gated proposal loop.

Entry point:
    python -m brain_one <command> [...]
"""

from __future__ import annotations

from .config import BrainOneConfig, PRESETS

__all__ = ["BrainOneConfig", "PRESETS"]
__version__ = "0.1.0"
