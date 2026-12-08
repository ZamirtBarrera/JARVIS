"""
Memoria conversacional por sesión: historial en RAM con ventana deslizante.

Limita el número de mensajes para no saturar el contexto de los modelos locales.
"""

from __future__ import annotations

from typing import Literal

Role = Literal["user", "assistant"]


class ConversationMemory:
    """Gestiona mensajes user/assistant de una sesión con recorte automático."""

    def __init__(
        self,
        session_id: str = "default",
        max_messages: int = 24,
    ) -> None:
        if max_messages < 2:
            raise ValueError("max_messages debe ser al menos 2 (p. ej. un turno).")
        self._session_id = session_id
        self._max_messages = max_messages
        self._messages: list[dict[str, str]] = []

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def max_messages(self) -> int:
        return self._max_messages

    def __len__(self) -> int:
        return len(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def add_user(self, content: str) -> None:
        self._append("user", content)

    def add_assistant(self, content: str) -> None:
        self._append("assistant", content)

    def _append(self, role: Role, content: str) -> None:
        text = content.strip()
        if not text:
            return
        self._messages.append({"role": role, "content": text})
        self._apply_sliding_window()

    def _apply_sliding_window(self) -> None:
        while len(self._messages) > self._max_messages:
            self._messages.pop(0)

    def get_messages(self) -> list[dict[str, str]]:
        """Copia del historial listo para la API chat de Ollama (sin system)."""
        return [dict(m) for m in self._messages]

    def router_context(
        self,
        max_messages: int = 8,
        max_total_chars: int | None = 2048,
    ) -> str:
        """
        Texto compacto del historial reciente para el agente de razonamiento.

        No incluye el mensaje actual; ``main`` lo añade aparte.
        Si ``max_total_chars`` no es None y el texto excede ese tamaño, se conserva
        el final (mensajes más recientes) para no castigar al modelo pequeño (p. ej. 3B).
        """
        if not self._messages:
            return ""
        n = max(0, min(max_messages, len(self._messages)))
        chunk = self._messages[-n:]
        lines: list[str] = []
        for m in chunk:
            label = "Usuario" if m["role"] == "user" else "JARVIS"
            lines.append(f"{label}: {m['content']}")
        text = "\n".join(lines)
        if max_total_chars is not None and len(text) > max_total_chars:
            text = text[-max_total_chars:]
            cut = text.find("\n")
            if cut != -1:
                text = text[cut + 1 :]
        return text
