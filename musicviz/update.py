"""Aviso de versión nueva: consulta el último release publicado en GitHub (como mucho una vez al día).

Sólo hace una petición GET anónima a la API pública de GitHub; no envía datos del usuario. Se desactiva desde
el menú Ayuda de la interfaz o con la variable de entorno MUSICVIZ_NO_UPDATE_CHECK=1.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Callable, Optional

from . import __version__

REPO = "MaoCars/video_editor"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
CHECK_INTERVAL = 24 * 3600


def parse_version(text: str) -> tuple[int, ...]:
    """'v0.2.10' -> (0, 2, 10). Ignora sufijos como '-beta'. Texto sin números -> ()."""
    nums = re.findall(r"\d+", str(text).split("-")[0].split("+")[0])
    return tuple(int(n) for n in nums[:4])


def is_newer(latest: str, current: str) -> bool:
    a, b = parse_version(latest), parse_version(current)
    return bool(a) and a > b


def fetch_latest(timeout: float = 6.0) -> Optional[dict]:
    """{'version', 'url', 'name'} del último release publicado, o None si no se pudo consultar."""
    req = urllib.request.Request(LATEST_API, headers={"Accept": "application/vnd.github+json", "User-Agent": f"musicviz/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL fija https
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - sin red, límite de la API, proxy...: el aviso simplemente no aparece
        return None
    tag = data.get("tag_name") or ""
    if not parse_version(tag) or data.get("draft") or data.get("prerelease"):
        return None
    return {"version": tag.lstrip("vV"), "url": data.get("html_url") or RELEASES_PAGE, "name": data.get("name") or tag}


def disabled_by_env() -> bool:
    return bool(os.environ.get("MUSICVIZ_NO_UPDATE_CHECK"))


def check_for_update(
    current: str = __version__,
    *,
    force: bool = False,
    fetch: Callable[[], Optional[dict]] = fetch_latest,
    now: Callable[[], float] = time.time,
) -> tuple[Optional[dict], bool]:
    """(release más nuevo que `current` o None, si la consulta funcionó).

    Sin `force` respeta la preferencia `check_updates` y consulta GitHub como mucho cada 24 h; entre consultas usa
    el último resultado guardado, así el aviso sigue apareciendo sin volver a usar la red.
    """
    from .gui.settings import load_settings, save_settings

    settings = load_settings()
    if not force and (disabled_by_env() or not settings.get("check_updates", True)):
        return None, True
    t = now()
    cached = settings.get("latest_release")
    if not force and isinstance(cached, dict) and t - float(settings.get("last_update_check", 0)) < CHECK_INTERVAL:
        info, ok = cached, True
    else:
        info = fetch()
        ok = info is not None
        if ok:
            save_settings(last_update_check=t, latest_release=info)
    if info and is_newer(info.get("version", ""), current):
        return info, ok
    return None, ok
