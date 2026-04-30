"""Cliente Ollama para el cerebro de JARVIS."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_project_root))

import httpx
import ollama

from config.settings import OLLAMA_BASE_URL


class JarvisBrain:
    """Abstrae la generación de texto contra un servidor Ollama local o remoto."""

    def __init__(self, model: str, base_url: str | None = None) -> None:
        self._model = model
        host = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self._client = ollama.Client(host=host)

    @property
    def model(self) -> str:
        return self._model

    def generate_response(self, prompt: str, system_prompt: str) -> str:
        """
        Genera una respuesta del modelo dado el mensaje del usuario y el system prompt.
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            response: dict[str, Any] = self._client.chat(
                model=self._model,
                messages=messages,
            )
        except httpx.ConnectError as exc:
            raise ConnectionError(
                "No se pudo conectar con el servidor Ollama. "
                "Compruebe que Ollama esté en ejecución y que "
                f"OLLAMA_BASE_URL sea correcta ({OLLAMA_BASE_URL})."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                "Tiempo de espera agotado al contactar con Ollama."
            ) from exc
        except ollama.ResponseError as exc:
            raise ConnectionError(
                f"Ollama devolvió un error: {exc.status_code} — {exc}"
            ) from exc

        message = response.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Respuesta de Ollama sin campo 'message.content' válido.")
        return content


if __name__ == "__main__":
    # Test de integración ligero: requiere Ollama arriba y el modelo disponible.
    from config.settings import MODEL_BRAIN

    brain = JarvisBrain(model=MODEL_BRAIN)
    try:
        out = brain.generate_response(
            prompt="Responde solo: OK",
            system_prompt="Eres un asistente de pruebas. Sé extremadamente breve.",
        )
    except ConnectionError as e:
        print("INTEGRATION_SKIP:", e, file=sys.stderr)
        sys.exit(0)
    assert isinstance(out, str) and len(out) > 0
    print("INTEGRATION_OK:", out[:200])
