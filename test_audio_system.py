"""
Prueba rápida del sistema de pitidos (Ears / feedback antes de STT).

Ejecutar desde la raíz del proyecto:
    python test_audio_system.py
"""

from __future__ import annotations

import sys
import time

from media.audio_utils import play_listen_end, play_listen_start


def main() -> None:
    if sys.platform != "win32":
        print(
            "Aviso: fuera de Windows, play_listen_* puede ser no-op (sin winsound).",
            flush=True,
        )

    try:
        print("[AUDIO] Inicio de escucha (play_listen_start)…", flush=True)
        play_listen_start()
        print("[AUDIO] Esperando 2 s antes del segundo tono…", flush=True)
        time.sleep(2.0)
        print("[AUDIO] Fin de escucha (play_listen_end)…", flush=True)
        play_listen_end()
        print("[AUDIO] Secuencia completada.", flush=True)
    except (OSError, RuntimeError) as exc:
        print(f"[AUDIO] Error de audio o dispositivo: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 — cubrir drivers/dispositivo no estándar
        print(f"[AUDIO] Error inesperado: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
