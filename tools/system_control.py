"""
Control seguro del sistema operativo: solo alias conocidos o rutas locales verificadas.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


# Alias → ejecutable resoluble en PATH o ruta explícita (Windows).
_APP_ALIASES: dict[str, str] = {
    "notepad": "notepad",
    "bloc de notas": "notepad",
    "calculadora": "calc",
    "calc": "calc",
    "calculator": "calc",
    "explorador": "explorer",
    "explorer": "explorer",
    "explorador de archivos": "explorer",
    "paint": "mspaint",
    "pintura": "mspaint",
    "mspaint": "mspaint",
    "cmd": "cmd",
    "terminal": "cmd",
    "powershell": "powershell",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "chrome": "chrome",
    "spotify": "spotify",
}


_UNSAFE_SHELL_CHARS = re.compile(r'[&|;<>`$(){}\n\r]')


def _is_probably_safe_path(candidate: str) -> bool:
    if _UNSAFE_SHELL_CHARS.search(candidate):
        return False
    if candidate.strip() != candidate:
        return False
    return True


def execute_command(command: str) -> str:
    """
    Abre una aplicación común o un archivo/carpeta existente de forma acotada.

    - Si ``command`` coincide con un alias conocido, se lanza el ejecutable asociado.
    - Si no, solo se acepta una ruta local que exista (archivo o carpeta) y se usa ``os.startfile`` en Windows.
    """
    raw = command.strip()
    if not raw:
        return "No se indicó qué abrir."

    key = raw.lower()
    if key in _APP_ALIASES:
        exe = _APP_ALIASES[key]
        try:
            if sys.platform == "win32":
                subprocess.Popen(
                    exe,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.Popen([exe], start_new_session=True)
        except OSError as exc:
            return f"No pude iniciar «{exe}»: {exc}"
        return f"Aplicación iniciada: {exe}"

    expanded = os.path.expandvars(os.path.expanduser(raw))
    path = Path(expanded)
    try:
        resolved = path.resolve()
    except OSError:
        return "La ruta indicada no es válida."

    if not _is_probably_safe_path(raw):
        return "Por seguridad no se ejecutan comandos con caracteres especiales."

    if resolved.is_file() or resolved.is_dir():
        if sys.platform != "win32":
            return "Apertura por ruta solo está implementada en Windows."
        try:
            os.startfile(str(resolved))  # noqa: S606 — uso intencional y acotado
        except OSError as exc:
            return f"No pude abrir la ruta: {exc}"
        return f"Abierto: {resolved}"

    return (
        f"No reconozco «{raw}» como aplicación conocida ni como ruta existente. "
        "Use un alias (notepad, calc, explorer, …) o una ruta válida."
    )
