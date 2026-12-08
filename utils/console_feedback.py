"""Indicadores de consola durante operaciones largas (sin dependencias externas)."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

_FRAMES = ("|", "/", "-", "\\")


@contextmanager
def thinking_spinner(message: str, stream: TextIO = sys.stdout) -> Iterator[None]:
    """
    Muestra un spinner en la misma línea mientras corre el bloque ``with``.
    Limpia la línea al salir.
    """
    stop = threading.Event()

    def _run() -> None:
        i = 0
        while not stop.wait(0.1):
            frame = _FRAMES[i % len(_FRAMES)]
            stream.write(f"\r[SISTEMA] {frame} {message}")
            stream.flush()
            i += 1

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=0.35)
        stream.write("\r" + " " * min(120, len(message) + 24) + "\r")
        stream.flush()
