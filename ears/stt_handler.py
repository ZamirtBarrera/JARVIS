"""

Voz a texto con Faster-Whisper + PyAudio y VAD por silencio (Fase 1.4.1 — Escucha activa).



El modelo se carga una sola vez en ``SpeechToTextHandler`` (**CPU** + ``int8`` para estabilidad sin CUDA).

Los pitidos de escucha los coordina ``main``; este módulo solo captura y transcribe.

"""



from __future__ import annotations



from typing import Any

import threading

import numpy as np



from config.jarvis_logging import get_jarvis_logger

from config.settings import (

    WHISPER_ENERGY_THRESHOLD,

    WHISPER_IDLE_TIMEOUT_S,

    WHISPER_MAX_RECORD_S,

    WHISPER_MIN_SPEECH_MS,

    WHISPER_MODEL,

    WHISPER_VAD_SILENCE_MS,

)



_LOG = get_jarvis_logger()



SAMPLE_RATE = 16_000

CHUNK_SAMPLES = 1024

_LISTEN_STOP = threading.Event()


def request_stt_listen_stop() -> None:
    """Solicita salir de ``listen()`` lo antes posible (p. ej. Ctrl+C / SIGINT)."""
    _LISTEN_STOP.set()


def reset_stt_listen_stop() -> None:
    """Limpia la petición de parada al iniciar una nueva escucha."""
    _LISTEN_STOP.clear()



def _pcm_rms_int16(chunk: bytes) -> float:

    arr = np.frombuffer(chunk, dtype=np.int16)

    if arr.size == 0:

        return 0.0

    return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))





def _load_whisper_once(model_size: str) -> Any:

    """Carga Faster-Whisper siempre en CPU con ``int8`` (evita DLL CUDA / drivers)."""

    from faster_whisper import WhisperModel as WM

    device, compute = "cpu", "int8"

    model = WM(model_size, device=device, compute_type=compute)

    _LOG.info(

        "Faster-Whisper listo | modelo=%s device=%s compute=%s",

        model_size,

        device,

        compute,

    )

    print(

        f"[STT] Faster-Whisper '{model_size}' en {device} ({compute}).",

        flush=True,

    )

    return model





class SpeechToTextHandler:

    """Escucha por micrófono y transcribe con Faster-Whisper."""



    def __init__(self, model_size: str | None = None) -> None:

        size = (model_size or WHISPER_MODEL).strip()

        self._model_size = size

        self._model = _load_whisper_once(size)



    def listen(self) -> str:

        """

        Graba audio del micrófono (PyAudio) hasta detectar silencio prolongado (VAD por RMS)

        y devuelve el texto transcrito.



        No reproduce pitidos; el caller suele usar ``play_listen_start`` / ``play_listen_end``.

        """

        import pyaudio



        chunk_sec = CHUNK_SAMPLES / SAMPLE_RATE

        silence_chunks = max(1, int((WHISPER_VAD_SILENCE_MS / 1000.0) / chunk_sec))

        min_speech_chunks = max(1, int((WHISPER_MIN_SPEECH_MS / 1000.0) / chunk_sec))

        max_chunks = int(WHISPER_MAX_RECORD_S / chunk_sec)

        idle_chunks = int(WHISPER_IDLE_TIMEOUT_S / chunk_sec)

        threshold = WHISPER_ENERGY_THRESHOLD

        reset_stt_listen_stop()

        pa = pyaudio.PyAudio()

        stream = None

        chunks: list[bytes] = []

        try:

            try:

                stream = pa.open(

                    format=pyaudio.paInt16,

                    channels=1,

                    rate=SAMPLE_RATE,

                    input=True,

                    frames_per_buffer=CHUNK_SAMPLES,

                )

            except OSError as exc:

                _LOG.exception("Micrófono no disponible u ocupado: %s", exc)

                raise



            recording = False

            silence_run = 0

            speech_chunks = 0

            idle_run = 0



            while True:

                try:

                    data = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)

                except OSError as exc:

                    _LOG.exception("Lectura de audio fallida: %s", exc)

                    raise

                if _LISTEN_STOP.is_set():
                    _LOG.info("STT: señal de parada; cerrando stream de captura.")
                    chunks.clear()
                    break

                rms = _pcm_rms_int16(data)



                if not recording:

                    idle_run += 1

                    if idle_run >= idle_chunks:

                        _LOG.info("STT: tiempo máximo de espera sin habla; abortando toma.")

                        return ""

                    if rms >= threshold:

                        recording = True

                        speech_chunks = 1

                        silence_run = 0

                        chunks = [data]

                        _LOG.debug("STT: inicio de voz detectado (rms=%.1f)", rms)

                    continue



                chunks.append(data)

                speech_chunks += 1

                if rms < threshold:

                    silence_run += 1

                    if (

                        speech_chunks >= min_speech_chunks

                        and silence_run >= silence_chunks

                    ):

                        break

                else:

                    silence_run = 0



                if speech_chunks >= max_chunks:

                    _LOG.warning("STT: duración máxima de grabación alcanzada.")

                    break

        finally:

            if stream is not None:

                try:

                    stream.stop_stream()

                    stream.close()

                except OSError:

                    pass

            pa.terminate()

        if _LISTEN_STOP.is_set():
            return ""

        if not chunks:

            return ""



        pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)

        if pcm.size < SAMPLE_RATE * 0.2:

            _LOG.info("STT: muestra demasiado corta; ignorando.")

            return ""



        audio = (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)

        segments, _info = self._model.transcribe(

            audio,

            language=None,

            vad_filter=True,

            vad_parameters={"min_silence_duration_ms": WHISPER_VAD_SILENCE_MS},

        )

        parts: list[str] = []

        for seg in segments:

            parts.append(seg.text.strip())

        text = " ".join(p for p in parts if p).strip()

        _LOG.info("STT transcrito (%d chars): %s", len(text), text[:500])

        return text



    def listen_and_transcribe(self) -> str:

        """Alias retrocompatible con ``listen()``."""

        return self.listen()


