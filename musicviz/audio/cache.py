"""Caché en disco del análisis de audio (evita recalcular 1-3 s por canción al abrir proyectos)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import AudioConfig
from .analysis import AudioFeatures

CACHE_VERSION = 1
MAX_ENTRIES = 24
MAX_MB = 300  # tamaño máximo en disco (una canción de 3 min ocupa ~20 MB; una mezcla de 1 h, ~400 MB)
_ARRAYS = ("band_freqs", "spectrum", "bass", "mid", "treble", "rms", "onset", "beats", "beat_env", "kick", "kick_onsets", "drop", "energy_integral")


def cache_dir() -> Path:
    override = os.environ.get("MUSICVIZ_CACHE_DIR")
    if override:
        return Path(override)
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "musicviz" / "analysis"


def cache_key(cfg: AudioConfig, fps: float, sr: int) -> Optional[str]:
    try:
        st = os.stat(cfg.file)
    except OSError:
        return None
    payload = {"v": CACHE_VERSION, "file": os.path.abspath(cfg.file), "size": st.st_size, "mtime": int(st.st_mtime), "fps": fps, "sr": sr, "cfg": cfg.model_dump(mode="json", exclude={"file"})}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load(cfg: AudioConfig, fps: float, sr: int) -> Optional[AudioFeatures]:
    if os.environ.get("MUSICVIZ_NO_CACHE"):
        return None
    key = cache_key(cfg, fps, sr)
    if key is None:
        return None
    path = cache_dir() / f"{key}.npz"
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            arrays = {name: data[name] for name in _ARRAYS}
            waveform = data["waveform"].astype(np.float32) / 32767.0
        path.touch()  # LRU por fecha de acceso
        return AudioFeatures(sr=meta["sr"], fps=meta["fps"], n_frames=meta["n_frames"], duration=meta["duration"], bpm=meta["bpm"], waveform=waveform, **arrays)
    except Exception:  # noqa: BLE001 - caché corrupta: se ignora y se recalcula
        return None


def store(cfg: AudioConfig, fps: float, sr: int, features: AudioFeatures) -> None:
    if os.environ.get("MUSICVIZ_NO_CACHE"):
        return
    key = cache_key(cfg, fps, sr)
    if key is None:
        return
    try:
        d = cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        meta = {"sr": features.sr, "fps": features.fps, "n_frames": features.n_frames, "duration": features.duration, "bpm": features.bpm}
        arrays = {name: getattr(features, name) for name in _ARRAYS}
        wave16 = np.empty(len(features.waveform), np.int16)  # por bloques: sin una copia float32 entera de la señal
        step = 1 << 20
        for i in range(0, len(wave16), step):
            wave16[i:i + step] = np.clip(features.waveform[i:i + step] * 32767.0, -32768, 32767)
        tmp = d / f"{key}.tmp.npz"
        np.savez(tmp, meta=np.array(json.dumps(meta)), waveform=wave16, **arrays)
        tmp.replace(d / f"{key}.npz")
        _prune(d)
    except Exception:  # noqa: BLE001 - la caché nunca debe romper el análisis
        pass


def max_bytes() -> int:
    try:
        mb = float(os.environ.get("MUSICVIZ_CACHE_MAX_MB", MAX_MB))
    except ValueError:
        mb = MAX_MB
    return int(max(mb, 0) * 1024 * 1024)


def _prune(d: Path) -> None:
    """Borra las entradas menos usadas hasta quedar en MAX_ENTRIES y en el tamaño máximo. La más reciente se
    conserva siempre (aunque sola supere el límite), para no recalcular la canción que se está editando."""
    files = []
    for p in d.glob("*.npz"):
        try:
            st = p.stat()
        except OSError:
            continue
        files.append((st.st_mtime, st.st_size, p))
    files.sort(key=lambda f: f[0], reverse=True)
    limit = max_bytes()
    kept = total = 0
    for i, (_, size, path) in enumerate(files):
        if i == 0 or (kept < MAX_ENTRIES and total + size <= limit):
            kept += 1
            total += size
            continue
        try:
            path.unlink()
        except OSError:
            pass


def clear() -> int:
    d = cache_dir()
    n = 0
    for f in d.glob("*.npz") if d.is_dir() else []:
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n
