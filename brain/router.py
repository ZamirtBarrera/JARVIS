"""
Agente de razonamiento: clasifica intención y, si aplica, elige herramienta y parámetros en JSON.

Usa el mismo modelo Ollama que el chat cuando están unificados (p. ej. llama3.2:3b).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from brain.llm_handler import JARVIS_IDENTITY, JarvisBrain
from config.jarvis_logging import get_jarvis_logger

_LOG = get_jarvis_logger()


class RouteIntent(str, Enum):
    """Intención principal del mensaje del usuario."""

    ACTION = "action"
    CONVERSATION = "conversation"


_ROUTER_SYSTEM_PROMPT = JARVIS_IDENTITY + """

Eres el módulo de razonamiento de JARVIS. Analizas el mensaje del usuario y respondes SOLO con un objeto JSON válido (sin markdown, sin texto antes ni después).

Esquema obligatorio:
{
  "intent": "action" | "conversation",
  "tool": null | "system_control",
  "command": null | string,
  "reason": string breve en español
}

Reglas:
- "intent" es "action" si el usuario pide abrir, lanzar, iniciar o ejecutar algo en el equipo (aplicación, archivo, carpeta, explorador, calculadora, navegador, etc.).
- "intent" es "conversation" para preguntas, charla, explicaciones o tareas que no requieran tocar el sistema.
- Si intent es "action" y implica abrir algo en Windows, usa "tool": "system_control" y "command":
  - Para apps comunes usa un identificador corto en minúsculas: notepad, calc, explorer, mspaint, chrome, edge, cmd, powershell, spotify, etc.
  - Si el usuario da una ruta de archivo o carpeta explícita y creíble, pon esa ruta exacta en "command".
- Si intent es "conversation", "tool" y "command" deben ser null.
- No inventes rutas. Si no estás seguro del objetivo de una acción, usa "conversation".
"""


@dataclass(frozen=True, slots=True)
class RouterDecision:
    """Salida parse del agente de razonamiento."""

    intent: RouteIntent
    tool: str | None
    command: str | None
    reason: str


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[1:-1]
        elif lines:
            lines = lines[1:]
        cleaned = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    for i, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("No se pudo parsear JSON desde la respuesta del modelo.")


def _normalize_decision(data: dict[str, Any]) -> RouterDecision:
    intent_raw = data.get("intent")
    if intent_raw == RouteIntent.ACTION.value:
        intent = RouteIntent.ACTION
    else:
        intent = RouteIntent.CONVERSATION

    tool = data.get("tool")
    if tool is not None and not isinstance(tool, str):
        tool = None
    command = data.get("command")
    if command is not None and not isinstance(command, str):
        command = str(command) if command is not None else None

    reason = data.get("reason")
    if not isinstance(reason, str):
        reason = ""

    if intent is RouteIntent.CONVERSATION:
        return RouterDecision(
            intent=intent,
            tool=None,
            command=None,
            reason=reason or "Conversación general.",
        )

    if tool != "system_control":
        return RouterDecision(
            intent=RouteIntent.CONVERSATION,
            tool=None,
            command=None,
            reason=reason or "Acción no soportada o ambigua; se trata como conversación.",
        )

    cmd = (command or "").strip()
    if not cmd:
        return RouterDecision(
            intent=RouteIntent.CONVERSATION,
            tool=None,
            command=None,
            reason="Acción sin comando concreto; se deriva a conversación.",
        )

    return RouterDecision(
        intent=RouteIntent.ACTION,
        tool="system_control",
        command=cmd,
        reason=reason,
    )


def analyze_user_message(
    user_text: str,
    reasoning_brain: JarvisBrain,
    history_context: str | None = None,
    *,
    echo_metrics_console: bool = True,
) -> RouterDecision:
    """
    Usa el cerebro (MODEL_BRAIN) para clasificar intención y herramienta en JSON estructurado.

    ``history_context`` es un resumen textual de turnos previos (sin el mensaje actual).
    """
    ctx = (history_context or "").strip()
    if ctx:
        prompt = (
            "Historial reciente de la sesión (el último mensaje del usuario va aparte):\n"
            f"{ctx}\n\n"
            f'Mensaje actual del usuario:\n"""{user_text}"""'
        )
    else:
        prompt = f'Mensaje del usuario:\n"""{user_text}"""'

    raw = reasoning_brain.generate_response(
        prompt=prompt,
        system_prompt=_ROUTER_SYSTEM_PROMPT,
        echo_metrics_console=echo_metrics_console,
    )
    _LOG.debug("Router salida cruda LLM (%d chars): %s", len(raw), raw)

    try:
        data = _extract_json_object(raw)
    except ValueError as exc:
        _LOG.exception("Router JSON inválido: %s", exc)
        raise

    _LOG.info("Router JSON parseado: %s", json.dumps(data, ensure_ascii=False))

    decision = _normalize_decision(data)
    _LOG.info(
        "Router decisión normalizada: intent=%s tool=%s command=%s reason=%s",
        decision.intent.value,
        decision.tool,
        decision.command,
        decision.reason,
    )
    return decision
