"""
Texto a voz con Piper (ONNX) y reproducción vía sounddevice (Fase 1.4 — Mouth).

La voz se carga una sola vez con ``use_cuda=False`` (CPU). Por defecto: español ligero ``es_ES-carlfm-x_low``.
Si faltan los ficheros ``.onnx`` / ``.json``, se pueden descargar automáticamente (red).
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd

from config.jarvis_logging import get_jarvis_logger
from config.settings import (
    PIPER_AUTO_DOWNLOAD,
    PIPER_VOICES_DIR,
    PIPER_VOICE_ID,
)

_LOG = get_jarvis_logger()

_TTS_PLAY_LOCK = threading.Lock()


def stop_tts_playback() -> None:
    """Detiene la reproducción actual de sounddevice (p. ej. interrupción usuario)."""
    try:
        sd.stop()
    except Exception:  # noqa: BLE001
        pass


def _strip_for_speech(text: str) -> str:
    """Quita marcado mínimo que no aporta al habla."""
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"#+\s*", "", t)
    return t.strip()


def _ensure_voice_files(voice_id: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{voice_id}.onnx"
    cfg_path = directory / f"{voice_id}.onnx.json"
    if model_path.is_file() and cfg_path.is_file():
        return model_path
    if not PIPER_AUTO_DOWNLOAD:
        raise FileNotFoundError(
            f"Faltan modelos Piper en {directory} para '{voice_id}'. "
            "Configure PIPER_AUTO_DOWNLOAD=1 o descargue la voz manualmente "
            f"(python -m piper.download_voices {voice_id} --data-dir {directory})."
        )
    _LOG.info("Descargando voz Piper %s → %s", voice_id, directory)
    print(f"[TTS] Descargando voz Piper '{voice_id}' (primera vez)…", flush=True)
    from piper.download_voices import download_voice

    download_voice(voice_id, directory, force_redownload=False)
    if not model_path.is_file():
        raise FileNotFoundError(f"No se encontró tras descarga: {model_path}")
    return model_path


def _load_piper_voice(model_path: Path) -> object:
    from piper.voice import PiperVoice

    return PiperVoice.load(str(model_path), use_cuda=False)


class TextToSpeechHandler:
    """Síntesis Piper + reproducción inmediata."""

    def __init__(
        self,
        voice_id: str | None = None,
        voices_dir: Path | None = None,
    ) -> None:
        vid = (voice_id or PIPER_VOICE_ID).strip()
        vdir = voices_dir or PIPER_VOICES_DIR
        self._voice_id = vid
        self._voices_dir = Path(vdir)
        onnx = _ensure_voice_files(vid, self._voices_dir)
        self._voice = _load_piper_voice(onnx)
        _LOG.info("TTS Piper listo | voz=%s | dir=%s", vid, self._voices_dir)

    def speak(self, text: str) -> None:
        """Bloquea hasta terminar la reproducción (hilo seguro con lock)."""
        if not text or not text.strip():
            return
        utterance = _strip_for_speech(text)
        if not utterance:
            return
        with _TTS_PLAY_LOCK:
            try:
                for chunk in self._voice.synthesize(utterance):
                    sd.play(
                        np.asarray(chunk.audio_float_array, dtype=np.float32),
                        chunk.sample_rate,
                    )
                    sd.wait()
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("Error TTS/reproducción: %s", exc)
                raise

    def speak_async(self, text: str) -> threading.Thread:
        """
        Inicia la locución en segundo plano (para solapar con impresión de métricas).
        El caller puede hacer ``thread.join()`` cuando quiera bloquear hasta el fin.
        """

        def _run() -> None:
            try:
                self.speak(text)
            except Exception:  # noqa: BLE001
                _LOG.exception("speak_async falló")

        # daemon=True: el proceso puede terminar sin esperar a que termine el audio.
        t = threading.Thread(target=_run, daemon=True, name="jarvis-tts")
        t.start()
        return t
