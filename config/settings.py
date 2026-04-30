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


MODEL_BRAIN: str = _require("MODEL_BRAIN")
MODEL_CHAT: str = _require("MODEL_CHAT")
OLLAMA_BASE_URL: str = _require("OLLAMA_BASE_URL")
