"""Punto de entrada: bucle conversacional por consola con Ollama."""

from __future__ import annotations

import sys

from brain.llm_handler import JarvisBrain
from brain.router import RouteIntent, analyze_user_message
from config.settings import MODEL_BRAIN, MODEL_CHAT
from tools.system_control import execute_command


def main() -> None:
    chat_system = (
        "Eres JARVIS, un asistente conversacional útil y conciso. "
        "Responde en el mismo idioma que el usuario salvo que pida otro."
    )
    reasoning_brain = JarvisBrain(model=MODEL_BRAIN)
    chat_brain = JarvisBrain(model=MODEL_CHAT)

    print("JARVIS — razonamiento:", MODEL_BRAIN, "| chat:", MODEL_CHAT)
    print("Comandos: /salir o Ctrl+C para terminar.\n")

    while True:
        try:
            user = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not user:
            continue
        if user.lower() in {"/salir", "exit", "quit"}:
            print("Hasta luego.")
            break

        try:
            decision = analyze_user_message(user, reasoning_brain)
        except (ConnectionError, ValueError) as exc:
            print("Error al analizar la intención:", exc, file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001
            print("Error inesperado (router):", exc, file=sys.stderr)
            continue

        if (
            decision.intent is RouteIntent.ACTION
            and decision.tool == "system_control"
            and decision.command
        ):
            outcome = execute_command(decision.command)
            # Confirmación explícita al usuario (texto / “voz” simulada en consola)
            print(
                "JARVIS:",
                f"He ejecutado la acción en el sistema. {outcome}",
                end="\n\n",
            )
            continue

        try:
            reply = chat_brain.generate_response(prompt=user, system_prompt=chat_system)
        except ConnectionError as exc:
            print("Error de conexión con Ollama:", exc, file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001
            print("Error inesperado:", exc, file=sys.stderr)
            continue

        print("JARVIS:", reply, end="\n\n")


if __name__ == "__main__":
    main()
