"""Preferencias de la interfaz (JSON en la carpeta de configuración del usuario)."""
from __future__ import annotations

import json
from typing import Any

from .recent import config_dir


def settings_file():
    return config_dir() / "settings.json"


def load_settings() -> dict[str, Any]:
    try:
        data = json.loads(settings_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(**changes: Any) -> dict[str, Any]:
    """Actualiza las claves indicadas y guarda. Devuelve las preferencias completas."""
    data = load_settings()
    data.update(changes)
    path = settings_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass
    return data
