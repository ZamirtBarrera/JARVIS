"""Punto de entrada: bucle conversacional por consola con Ollama."""

from __future__ import annotations

import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from brain.llm_handler import JARVIS_IDENTITY, JarvisBrain, format_metrics_line
from brain.memory_manager import ConversationMemory
from brain.router import RouteIntent, analyze_user_message
from config.jarvis_logging import get_jarvis_logger, setup_jarvis_logging
from config.settings import (
    MEMORY_MAX_MESSAGES,
    MEMORY_ROUTER_CONTEXT_MESSAGES,
    MEMORY_ROUTER_MAX_CHARS,
    MODEL_BRAIN,
    MODEL_CHAT,
)
from ears.stt_handler import SpeechToTextHandler, request_stt_listen_stop
from media.audio_utils import play_listen_end, play_listen_start
from mouth.tts_handler import TextToSpeechHandler, stop_tts_playback
from tools.system_control import execute_command
from utils.console_feedback import thinking_spinner

_LOG = get_jarvis_logger()

_T = TypeVar("_T")


def _retry_after_ollama_500(label: str, fn: Callable[[], _T]) -> _T:
    """Un reintento en capa principal tras 500, además del que ya hace ``JarvisBrain.chat``."""
    try:
        return fn()
    except ConnectionError as exc:
        if "500" not in str(exc):
            raise
        print(
            f"[SISTEMA] {label}: error 500; esperando 2s y reintentando…",
            flush=True,
        )
        _LOG.warning("Reintento en main tras HTTP 500 | %s", label)
        time.sleep(2)
        return fn()


def _cleanup_jarvis_audio() -> None:
    """Detiene reproducción TTS y solicita cierre inmediato del stream STT si está activo."""
    stop_tts_playback()
    request_stt_listen_stop()
    _LOG.info("Limpieza de recursos de audio (TTS/STT).")


def _sigint_handler(signum: int, frame: object | None) -> None:
    """Ctrl+C: parar audio y propagar KeyboardInterrupt al bucle principal."""
    _ = signum, frame
    stop_tts_playback()
    request_stt_listen_stop()
    raise KeyboardInterrupt


def _ollama_err_hint(exc: BaseException) -> None:
    text = str(exc)
    if "500" in text or "terminat" in text.lower():
        print(
            "(Sugerencia VRAM: ver sección Troubleshooting en docs/estructura_jarvis.md)",
            file=sys.stderr,
        )


def _latency_footer(
    router_s: float | None,
    chat_s: float | None,
    model_label: str,
) -> None:
    total = (router_s or 0.0) + (chat_s or 0.0)
    print(f"[Latencia: {total:.1f}s | Modelo: {model_label}]", flush=True)


def _prompt_user_line(stt_getter: Callable[[], SpeechToTextHandler | None]) -> str:
    """
    Enter vacío → micrófono (STT). Cualquier texto escrito → teclado (/salir, mensajes, etc.).
    ``stt_getter`` carga Whisper solo la primera vez que se usa el micrófono.
    """
    print(
        "(Enter = hablar al micrófono | escriba texto o comandos /… con teclado)",
        flush=True,
    )
    try:
        raw = input("Tú: ")
    except (EOFError, KeyboardInterrupt):
        raise
    line = raw.rstrip("\n")
    if line.strip() == "":
        stt = stt_getter()
        if stt is None:
            print("[AVISO] STT no inicializado; escriba en teclado.", flush=True)
            return ""
        try:
            print("[SISTEMA] Escuchando...", flush=True)
            play_listen_start()
            try:
                text = stt.listen()
            finally:
                play_listen_end()
        except OSError as exc:
            print(f"[STT] Micrófono u OS: {exc}", file=sys.stderr)
            _LOG.exception("STT OSError: %s", exc)
            return ""
        except RuntimeError as exc:
            print(f"[STT] Error transcribiendo: {exc}", file=sys.stderr)
            _LOG.exception("STT RuntimeError: %s", exc)
            return ""
        except Exception as exc:  # noqa: BLE001
            print(f"[STT] Error inesperado: {exc}", file=sys.stderr)
            _LOG.exception("STT fallo: %s", exc)
            return ""
        if text.strip():
            safe = text.replace('"', '\\"')
            print(f'[STT] Transcripción: "{safe}"', flush=True)
        return text.strip()
    return line.strip()


def main() -> None:
    setup_jarvis_logging(Path(__file__).resolve().parent)
    signal.signal(signal.SIGINT, _sigint_handler)

    _LOG.info(
        "Sesión CLI iniciada | MODEL_BRAIN=%s MODEL_CHAT=%s",
        MODEL_BRAIN,
        MODEL_CHAT,
    )

    chat_system = (
        f"{JARVIS_IDENTITY}\n\n"
        "Además: sé útil y conciso en conversación. "
        "Responde en el mismo idioma que el usuario salvo que pida otro."
    )
    reasoning_brain = JarvisBrain(model=MODEL_BRAIN)
    chat_brain = JarvisBrain(model=MODEL_CHAT)
    memory = ConversationMemory(max_messages=MEMORY_MAX_MESSAGES)

    stt_singleton: SpeechToTextHandler | None = None
    stt_mic_unusable = False

    def get_stt() -> SpeechToTextHandler | None:
        """Whisper: una sola instancia por sesión; carga diferida hasta el primer uso del micrófono."""
        nonlocal stt_singleton, stt_mic_unusable
        if stt_mic_unusable:
            return None
        if stt_singleton is not None:
            return stt_singleton
        try:
            stt_singleton = SpeechToTextHandler()
            print(
                "[SISTEMA] STT listo (Whisper cargado una vez; no durante la fase de solo texto).",
                flush=True,
            )
            _LOG.info("SpeechToTextHandler inicializado (carga diferida).")
        except (RuntimeError, ImportError, OSError) as exc:
            stt_mic_unusable = True
            print(
                f"[AVISO] Faster-Whisper no disponible; solo teclado. {exc}",
                flush=True,
            )
            _LOG.warning("SpeechToTextHandler no inicializado: %s", exc)
            return None
        return stt_singleton

    try:
        tts = TextToSpeechHandler()
    except (FileNotFoundError, ImportError, OSError, RuntimeError) as exc:
        print(f"[AVISO] Piper TTS no disponible; solo texto. {exc}", flush=True)
        _LOG.warning("TextToSpeechHandler no inicializado: %s", exc)
        tts = None

    if tts is not None:
        msg = "[SISTEMA] Iniciando STT/TTS en modo CPU para estabilidad."
        print(msg, flush=True)
        _LOG.info(msg)

    print("JARVIS — razonamiento:", MODEL_BRAIN, "| chat:", MODEL_CHAT)
    print("Memoria: hasta", MEMORY_MAX_MESSAGES, "mensajes en ventana deslizante.")
    print("Logs: logs/jarvis_debug.log\n")
    print("Comandos: /salir o Ctrl+C para terminar.\n")

    try:
        while True:
            try:
                user = _prompt_user_line(get_stt)
            except EOFError:
                print("\nHasta luego.")
                _LOG.info("Sesión finalizada por usuario (EOF)")
                break

            user = user.strip()
            if not user:
                continue
            if user.lower() in {"/salir", "exit", "quit"}:
                print("Hasta luego.")
                _LOG.info("Sesión finalizada por comando salir")
                break

            history_for_router = memory.router_context(
                max_messages=MEMORY_ROUTER_CONTEXT_MESSAGES,
                max_total_chars=MEMORY_ROUTER_MAX_CHARS,
            )

            router_wall: float | None = None
            try:
                def _router_turn():
                    with thinking_spinner(f"Razonando ({MODEL_BRAIN})…"):
                        return analyze_user_message(
                            user,
                            reasoning_brain,
                            history_context=history_for_router or None,
                            echo_metrics_console=False,
                        )

                decision = _retry_after_ollama_500("Router (Ollama)", _router_turn)
                if reasoning_brain.last_metrics:
                    print(
                        format_metrics_line(MODEL_BRAIN, reasoning_brain.last_metrics),
                        flush=True,
                    )
                if reasoning_brain.last_metrics:
                    router_wall = reasoning_brain.last_metrics.wall_seconds
            except (ConnectionError, ValueError) as exc:
                print("Error al analizar la intención:", exc, file=sys.stderr)
                _LOG.exception("Fallo en analyze_user_message: %s", exc)
                _ollama_err_hint(exc)
                continue
            except Exception as exc:  # noqa: BLE001
                print("Error inesperado (router):", exc, file=sys.stderr)
                _LOG.exception("Excepción no controlada en router: %s", exc)
                continue

            if (
                decision.intent is RouteIntent.ACTION
                and decision.tool == "system_control"
                and decision.command
            ):
                outcome = execute_command(decision.command)
                assistant_reply = f"He ejecutado la acción en el sistema. {outcome}"
                memory.add_user(user)
                memory.add_assistant(assistant_reply)
                _LOG.info("Acción sistema | command=%s outcome=%s", decision.command, outcome)
                if tts:
                    tts.speak_async(assistant_reply)
                print("JARVIS:", assistant_reply)
                _latency_footer(router_wall, None, MODEL_BRAIN)
                print(flush=True)
                continue

            prior = memory.get_messages()
            chat_messages: list[dict[str, str]] = [
                {"role": "system", "content": chat_system},
                *prior,
                {"role": "user", "content": user},
            ]
            chat_wall: float | None = None
            try:
                def _chat_turn() -> str:
                    with thinking_spinner(f"Generando respuesta ({MODEL_CHAT})…"):
                        return chat_brain.chat(chat_messages, echo_metrics_console=False)

                reply = _retry_after_ollama_500("Chat (Ollama)", _chat_turn)
                if tts and reply.strip():
                    tts.speak_async(reply)
                if chat_brain.last_metrics:
                    print(
                        format_metrics_line(MODEL_CHAT, chat_brain.last_metrics),
                        flush=True,
                    )
                if chat_brain.last_metrics:
                    chat_wall = chat_brain.last_metrics.wall_seconds
            except ConnectionError as exc:
                print("Error de conexión con Ollama:", exc, file=sys.stderr)
                _LOG.exception("Fallo chat Ollama: %s", exc)
                _ollama_err_hint(exc)
                continue
            except Exception as exc:  # noqa: BLE001
                print("Error inesperado:", exc, file=sys.stderr)
                _LOG.exception("Excepción en chat: %s", exc)
                continue

            memory.add_user(user)
            memory.add_assistant(reply)
            print("JARVIS:", reply)
            _latency_footer(router_wall, chat_wall, MODEL_CHAT)
            print(flush=True)

    except KeyboardInterrupt:
        print("\n[SISTEMA] Cerrando JARVIS de forma segura...", flush=True)
        _cleanup_jarvis_audio()
        print("Hasta luego.", flush=True)
        _LOG.info("Sesión finalizada por Ctrl+C / KeyboardInterrupt")


if __name__ == "__main__":
    main()
