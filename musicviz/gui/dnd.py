"""Arrastrar y soltar archivos sobre la ventana (extensión tkdnd vía tkinterdnd2).

Si la extensión no está disponible, la app funciona igual sin esta función.
"""
from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from typing import Callable

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".aif"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
PROJECT_EXT = {".yaml", ".yml"}


def classify(paths: list[str]) -> dict[str, list[str]]:
    """Reparte los archivos soltados por tipo: project, audio, image, video, other."""
    out: dict[str, list[str]] = {"project": [], "audio": [], "image": [], "video": [], "other": []}
    for p in paths:
        ext = Path(p).suffix.lower()
        kind = ("project" if ext in PROJECT_EXT else "audio" if ext in AUDIO_EXT else "image" if ext in IMAGE_EXT
                else "video" if ext in VIDEO_EXT else "other")
        out[kind].append(p)
    return out


def enable_file_drop(root: tk.Tk, widgets: list[tk.Misc], on_drop: Callable[[list[str], int, int], None]) -> bool:
    """Registra `widgets` (y lo que contienen) como destino de archivos. Devuelve False si no hay tkdnd.
    MUSICVIZ_NO_DND=1 lo desactiva (pruebas que crean muchas ventanas en un mismo proceso)."""
    if os.environ.get("MUSICVIZ_NO_DND"):
        return False
    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD

        TkinterDnD._require(root)
    except Exception as exc:  # noqa: BLE001 - sin la extensión, simplemente no hay arrastrar y soltar
        print(f"arrastrar y soltar no disponible: {exc}", file=sys.stderr)
        return False

    def handler(event):
        try:
            paths = [p for p in root.tk.splitlist(event.data) if p]
        except tk.TclError:
            paths = [event.data]
        on_drop(paths, int(getattr(event, "x_root", 0) or 0), int(getattr(event, "y_root", 0) or 0))
        return getattr(event, "action", "copy")

    ok = False
    registered = []
    for w in widgets:
        try:
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", handler)
            registered.append(w)
            ok = True
        except Exception as exc:  # noqa: BLE001
            print(f"arrastrar y soltar: no se pudo registrar {w}: {exc}", file=sys.stderr)
    root._dnd_targets = registered  # type: ignore[attr-defined]  - para liberarlos al cerrar
    return ok


def disable_file_drop(root: tk.Tk) -> None:
    """Quita los destinos registrados (en Windows libera el registro OLE de la ventana al cerrarla)."""
    for w in getattr(root, "_dnd_targets", []):
        try:
            w.drop_target_unregister()
        except Exception:  # noqa: BLE001
            pass
    root._dnd_targets = []  # type: ignore[attr-defined]
