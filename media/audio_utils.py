"""Utilidades de audio corto (retroalimentación sin dependencias pesadas)."""

from __future__ import annotations

import sys
from collections.abc import Callable


def _noop() -> None:
    pass


def _try_winsound_beep(freq: int, duration_ms: int) -> None:
    import winsound

    winsound.Beep(freq, duration_ms)


def _factory() -> tuple[Callable[[], None], Callable[[], None]]:
    if sys.platform == "win32":
        return (
            lambda: _try_winsound_beep(880, 80),
            lambda: _try_winsound_beep(524, 120),
        )
    return _noop, _noop


_start_fn, _end_fn = _factory()


def play_listen_start() -> None:
    """Señal auditiva breve: JARVIS empieza a escuchar."""
    try:
        _start_fn()
    except Exception:
        pass


def play_listen_end() -> None:
    """Señal auditiva breve: fin del turno de escucha."""
    try:
        _end_fn()
    except Exception:
        pass
