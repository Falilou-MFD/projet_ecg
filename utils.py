# =============================================================================
# UTILS.PY — Petits utilitaires transverses (V2)
# =============================================================================
"""Utilitaires transverses : console UTF-8, formatage."""

from __future__ import annotations

import sys


def enable_utf8_console() -> None:
    """Force UTF-8 sur stdout/stderr (évite les UnicodeEncodeError Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def fmt_pct(x: float, digits: int = 1) -> str:
    """Formate une proportion en pourcentage."""
    return f"{100.0 * float(x):.{digits}f} %"
