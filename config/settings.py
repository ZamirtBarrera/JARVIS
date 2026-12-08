"""Configuración centralizada cargada desde variables de entorno."""

from pathlib import Path

from dotenv import load_dotenv
import os

# Raíz del proyecto (directorio que contiene main.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _require(key: str) -> str:
    value = os.getenv(key)
    if value is None or value.strip() == "":
        raise RuntimeError(
            f"Falta la variable de entorno obligatoria: {key}. "
            "Revise el archivo .env en la raíz del proyecto."
        )
    return value.strip()


def _optional_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


# Mismo modelo para router y chat evita descargas VRAM inter-turno en GPUs ~4 GB.
_DEFAULT_OLLAMA_MODEL: str = "llama3.2:3b"
MODEL_BRAIN: str = _optional_str("MODEL_BRAIN", _DEFAULT_OLLAMA_MODEL)
MODEL_CHAT: str = _optional_str("MODEL_CHAT", _DEFAULT_OLLAMA_MODEL)
OLLAMA_BASE_URL: str = _require("OLLAMA_BASE_URL")


def _optional_int(key: str, default: int, minimum: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{key} debe ser un entero válido.") from exc
    if value < minimum:
        raise RuntimeError(f"{key} debe ser >= {minimum}.")
    return value


# Ventana de historial (cada turno suma user + assistant = 2 mensajes).
MEMORY_MAX_MESSAGES: int = _optional_int("MEMORY_MAX_MESSAGES", 24, minimum=2)


def _optional_router_char_limit(key: str, default: int) -> int | None:
    """Límite de caracteres para el texto de historial del router; 0 o negativo = sin límite."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{key} debe ser un entero válido.") from exc
    if value <= 0:
        return None
    return value


# Historial visto por el cerebro (router): mensajes bajos + tope en caracteres evita desbordar el contexto.
MEMORY_ROUTER_CONTEXT_MESSAGES: int = _optional_int(
    "MEMORY_ROUTER_CONTEXT_MESSAGES", 2, minimum=0
)
MEMORY_ROUTER_MAX_CHARS: int | None = _optional_router_char_limit(
    "MEMORY_ROUTER_MAX_CHARS", 1024
)


def _optional_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{key} debe ser un número decimal válido.") from exc


# STT (Faster-Whisper). "tiny" o "base"; multilingüe salvo "tiny.en" / "base.en".
WHISPER_MODEL: str = _optional_str("WHISPER_MODEL", "tiny")
WHISPER_VAD_SILENCE_MS: int = _optional_int("WHISPER_VAD_SILENCE_MS", 900, minimum=200)
WHISPER_MIN_SPEECH_MS: int = _optional_int("WHISPER_MIN_SPEECH_MS", 300, minimum=100)
WHISPER_MAX_RECORD_S: int = _optional_int("WHISPER_MAX_RECORD_S", 45, minimum=5)
WHISPER_ENERGY_THRESHOLD: float = _optional_float("WHISPER_ENERGY_THRESHOLD", 400.0)
WHISPER_IDLE_TIMEOUT_S: int = _optional_int("WHISPER_IDLE_TIMEOUT_S", 10, minimum=3)

# Piper TTS (voz española ligera por defecto: carlfm x_low).
PIPER_VOICE_ID: str = _optional_str("PIPER_VOICE_ID", "es_ES-carlfm-x_low")
PIPER_VOICES_DIR: Path = Path(
    _optional_str("PIPER_VOICES_DIR", str(_PROJECT_ROOT / "voices" / "piper"))
)
# Por defecto CPU para evitar fallos de DLL/driver CUDA en STT/TTS ligeros.
PIPER_USE_CUDA: bool = os.getenv("PIPER_USE_CUDA", "0").strip().lower() not in (
    "0",
    "false",
    "no",
)
PIPER_AUTO_DOWNLOAD: bool = os.getenv("PIPER_AUTO_DOWNLOAD", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
