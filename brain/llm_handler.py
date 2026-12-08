"""Cliente Ollama para el cerebro de JARVIS."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

if __name__ == "__main__":
    _project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_project_root))

import httpx
import ollama

from config.jarvis_logging import get_jarvis_logger
from config.settings import OLLAMA_BASE_URL

_LOG = get_jarvis_logger()

# Tiempo que Ollama conserva el modelo en VRAM tras cada petición (agresivo para ~4 GB).
OLLAMA_KEEP_ALIVE: Final[str] = "1m"
# Tras esta petición el modelo se descarga de VRAM de inmediato (API generate).
OLLAMA_UNLOAD_KEEP_ALIVE: Final[int] = 0

# Qué modelo dejó Ollama cargado tras la última inferencia exitosa (compartido entre instancias).
_last_ollama_model: str | None = None
_vram_lock = threading.Lock()

# Identidad breve para ahorrar tokens en system/router/chat.
JARVIS_IDENTITY: Final[str] = (
    "Soy JARVIS, un sistema operativo de agentes autónomos desarrollado por Zamir. "
    "Estoy ejecutándome localmente en hardware optimizado. "
    "No te presentes ni te compares con personajes de cine o ficción. "
    "Stack técnico: Llama 3.2 3B en Ollama (router JSON + conversación unificados). "
    "Si preguntan por modelos o arquitectura, responde con precisión; no inventes otros."
)


@dataclass(slots=True)
class OllamaCallMetrics:
    """Métricas de una llamada chat completada (tiempos en segundos)."""

    wall_seconds: float
    load_seconds: float | None
    generation_seconds: float | None
    prompt_eval_seconds: float | None
    model: str


def _response_as_dict(resp: Any) -> dict[str, Any]:
    if hasattr(resp, "model_dump"):
        return resp.model_dump()
    if isinstance(resp, dict):
        return resp
    raise TypeError(f"Tipo de respuesta Ollama no soportado: {type(resp)!r}")


def _ns_to_seconds(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value) / 1e9
    except (TypeError, ValueError):
        return None


def _extract_message_content(payload: dict[str, Any]) -> str:
    msg = payload.get("message")
    if msg is None:
        return ""
    if isinstance(msg, dict):
        c = msg.get("content")
    else:
        c = getattr(msg, "content", None)
    return c if isinstance(c, str) else ""


def _unload_model_from_vram(client: ollama.Client, model: str) -> None:
    """
    Pide a Ollama descargar el modelo de VRAM (keep_alive 0 en /api/generate).
    Ignora fallos: el modelo podría no estar cargado o el servidor estar bajo presión.
    """
    try:
        client.generate(
            model=model,
            prompt=".",
            keep_alive=OLLAMA_UNLOAD_KEEP_ALIVE,
            options={"num_predict": 1},
        )
    except (ollama.ResponseError, httpx.HTTPError, OSError):
        pass


def _prepare_model_switch(client: ollama.Client, target_model: str) -> None:
    """Si el último modelo en VRAM ya es el objetivo, no hace nada (evita descargas innecesarias)."""
    global _last_ollama_model
    target = target_model.strip()
    with _vram_lock:
        if _last_ollama_model is not None and _last_ollama_model.strip() == target:
            return
        prev = _last_ollama_model
        if prev is not None and prev.strip() != target:
            _LOG.info(
                "Cambio de modelo VRAM: descargando anterior=%s objetivo=%s",
                prev,
                target,
            )
            print(
                f"[SISTEMA] Liberando VRAM (modelo anterior: {prev})…",
                flush=True,
            )
            _unload_model_from_vram(client, prev)


def _mark_model_loaded(model: str) -> None:
    global _last_ollama_model
    with _vram_lock:
        _last_ollama_model = model.strip()


def format_metrics_line(model: str, m: OllamaCallMetrics) -> str:
    load = f"{m.load_seconds:.3f}s" if m.load_seconds is not None else "n/d"
    gen = f"{m.generation_seconds:.3f}s" if m.generation_seconds is not None else "n/d"
    wall = f"{m.wall_seconds:.3f}s"
    return (
        f"[METRICS] modelo={model} | carga≈{load} | generación≈{gen} | muro_total={wall}"
    )


class JarvisBrain:
    """Abstrae la generación de texto contra un servidor Ollama local o remoto."""

    def __init__(self, model: str, base_url: str | None = None) -> None:
        self._model = model
        self._host = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self._client = ollama.Client(host=self._host)
        self.last_metrics: OllamaCallMetrics | None = None

    def _recreate_client(self) -> None:
        _LOG.warning("Recreando cliente HTTP Ollama (host=%s)", self._host)
        self._client = ollama.Client(host=self._host)

    @property
    def model(self) -> str:
        return self._model

    def _chat_once(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        raw = self._client.chat(
            model=self._model,
            messages=messages,
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        return _response_as_dict(raw)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        echo_metrics_console: bool = True,
    ) -> str:
        """
        Envía una conversación multi-turno a Ollama (roles: system, user, assistant).
        Si el modelo difiere del último usado en esta sesión Ollama, intenta descargar el
        anterior de VRAM antes de inferir. Ante HTTP 500, recrea el cliente y reintenta una vez.
        """
        if not messages:
            raise ValueError("messages no puede estar vacío.")

        self.last_metrics = None
        _prepare_model_switch(self._client, self._model)

        def _run() -> str:
            t_wall0 = time.perf_counter()
            try:
                payload = self._chat_once(messages)
            except httpx.ConnectError as exc:
                _LOG.exception("Conexión Ollama fallida")
                raise ConnectionError(
                    "No se pudo conectar con el servidor Ollama. "
                    "Compruebe que Ollama esté en ejecución y que "
                    f"OLLAMA_BASE_URL sea correcta ({OLLAMA_BASE_URL})."
                ) from exc
            except httpx.TimeoutException as exc:
                _LOG.exception("Timeout Ollama")
                raise ConnectionError(
                    "Tiempo de espera agotado al contactar con Ollama."
                ) from exc

            wall = time.perf_counter() - t_wall0
            content = _extract_message_content(payload)
            if not isinstance(content, str) or content == "":
                raise RuntimeError("Respuesta de Ollama sin campo 'message.content' válido.")

            load_s = _ns_to_seconds(payload.get("load_duration"))
            gen_s = _ns_to_seconds(payload.get("eval_duration"))
            prompt_s = _ns_to_seconds(payload.get("prompt_eval_duration"))

            self.last_metrics = OllamaCallMetrics(
                wall_seconds=wall,
                load_seconds=load_s,
                generation_seconds=gen_s,
                prompt_eval_seconds=prompt_s,
                model=self._model,
            )
            line = format_metrics_line(self._model, self.last_metrics)
            if echo_metrics_console:
                print(line, flush=True)
            _LOG.info(line)

            return content

        attempt = 0
        while True:
            try:
                result = _run()
                _mark_model_loaded(self._model)
                return result
            except ollama.ResponseError as exc:
                code = getattr(exc, "status_code", -1)
                if code == 500 and attempt == 0:
                    _LOG.warning(
                        "Ollama HTTP 500 model=%s: esperando 2s y reintentando | error=%s",
                        self._model,
                        exc,
                    )
                    print(
                        "[SISTEMA] Ollama 500: esperando 2s antes de reintentar…",
                        flush=True,
                    )
                    time.sleep(2)
                    attempt += 1
                    self._recreate_client()
                    _prepare_model_switch(self._client, self._model)
                    continue
                _LOG.error("Ollama error HTTP %s: %s", code, exc)
                raise ConnectionError(
                    f"Ollama devolvió un error: {code} — {exc}"
                ) from exc
            except (ConnectionError, RuntimeError):
                raise

    def generate_response(
        self,
        prompt: str,
        system_prompt: str,
        *,
        echo_metrics_console: bool = True,
    ) -> str:
        """
        Genera una respuesta del modelo dado el mensaje del usuario y el system prompt.
        """
        return self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            echo_metrics_console=echo_metrics_console,
        )


if __name__ == "__main__":
    from config.jarvis_logging import setup_jarvis_logging
    from config.settings import MODEL_BRAIN

    setup_jarvis_logging()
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
