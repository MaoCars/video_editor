"""Render por lotes: varios videos seguidos con el mismo diseño, uno por canción.

El diseño sale de una plantilla (Trap Nation, NCS, Monstercat, con el mismo logo y fondo para todas) o del proyecto
abierto. En este último caso los textos cambian solos con cada canción: los marcadores {artista}, {titulo} y
{archivo} se sustituyen, y el artista y el título de la canción del proyecto se reemplazan por los de cada una.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import ProjectConfig
from .templates import guess_artist_title, make_from_template


@dataclass
class BatchJob:
    song: str
    project: ProjectConfig
    output: str

    @property
    def label(self) -> str:
        return Path(self.song).stem


@dataclass
class BatchResult:
    job: BatchJob
    ok: bool
    seconds: float = 0.0
    error: str = ""


@dataclass
class BatchSummary:
    results: list[BatchResult] = field(default_factory=list)
    cancelled: bool = False

    @property
    def done(self) -> list[BatchResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list[BatchResult]:
        return [r for r in self.results if not r.ok]


def _output_for(song: str, out_dir: Optional[str], suffix: str, taken: set[str]) -> str:
    folder = Path(out_dir) if out_dir else Path(song).parent
    stem = Path(song).stem
    path = folder / f"{stem}{suffix}"
    n = 2
    while str(path) in taken:  # dos canciones con el mismo nombre en carpetas distintas
        path = folder / f"{stem} ({n}){suffix}"
        n += 1
    taken.add(str(path))
    return str(path)


def plan_from_template(
    songs: list[str], key: str, *, logo: Optional[str] = None, background: Optional[str] = None,
    match_colors: bool = True, out_dir: Optional[str] = None,
) -> list[BatchJob]:
    taken: set[str] = set()
    jobs = []
    for song in songs:
        out = _output_for(song, out_dir, ".mp4", taken)
        p = make_from_template(key, song, logo=logo, background=background, match_colors=match_colors, output=out)
        jobs.append(BatchJob(song, p, out))
    return jobs


def _replace_ci(text: str, old: str, new: str) -> str:
    """Sustituye `old` sin distinguir mayúsculas; si el texto lo tenía en mayúsculas, pone `new` en mayúsculas."""
    if not old:
        return text

    def repl(m: re.Match) -> str:
        seg = m.group(0)
        return new.upper() if seg.isupper() else new

    return re.sub(re.escape(old), repl, text, flags=re.IGNORECASE)


def personalize_texts(project: ProjectConfig, song: str, previous_song: Optional[str] = None) -> ProjectConfig:
    """Adapta los textos del diseño a `song`: marcadores {artista}/{titulo}/{archivo} y los nombres de la canción anterior."""
    artist, title = guess_artist_title(song)
    old_artist, old_title = guess_artist_title(previous_song) if previous_song else ("", "")
    p = project.model_copy(deep=True)
    for i, layer in enumerate(p.layers):
        if layer.type != "text":
            continue
        text = layer.text
        text = text.replace("{artista}", artist).replace("{titulo}", title).replace("{título}", title).replace("{archivo}", Path(song).stem)
        if old_title:
            text = _replace_ci(text, old_title, title)
        if old_artist:
            text = _replace_ci(text, old_artist, artist)
        if text != layer.text:
            p.layers[i] = layer.model_copy(update={"text": text})
    caption = " - ".join(x for x in (artist, title) if x)
    if caption:
        p.name = caption
    return p


def plan_from_project(songs: list[str], project: ProjectConfig, *, out_dir: Optional[str] = None) -> list[BatchJob]:
    """Un video por canción con el diseño de `project`. Se renderiza cada canción entera (sin recorte de inicio/duración)."""
    taken: set[str] = set()
    suffix = Path(project.output.path or "x.mp4").suffix or ".mp4"
    previous = project.audio.file or None
    jobs = []
    for song in songs:
        p = personalize_texts(project, song, previous)
        p.audio = p.audio.model_copy(update={"file": song, "start": 0.0, "duration": None})
        out = _output_for(song, out_dir, suffix, taken)
        p.output = p.output.model_copy(update={"path": out})
        jobs.append(BatchJob(song, ProjectConfig.model_validate(p.model_dump()), out))
    return jobs


def run_batch(
    jobs: list[BatchJob],
    *,
    scale: float = 1.0,
    cancel: Optional[threading.Event] = None,
    on_start: Optional[Callable[[int, BatchJob], None]] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
    on_done: Optional[Callable[[BatchResult], None]] = None,
) -> BatchSummary:
    """Renderiza los trabajos en orden. Un fallo en una canción no detiene las demás; cancelar detiene el lote."""
    from .audio.analysis import AnalysisCancelled
    from .render.engine import analyze_project
    from .render.exporter import ExportCancelled, export_video

    summary = BatchSummary()
    for i, job in enumerate(jobs):
        if cancel is not None and cancel.is_set():
            summary.cancelled = True
            break
        if on_start:
            on_start(i, job)
        t0 = time.perf_counter()
        try:
            Path(job.output).parent.mkdir(parents=True, exist_ok=True)
            feats = analyze_project(job.project, cancel=cancel)
            export_video(
                job.project, feats, scale=scale, cancel=cancel,
                progress=(lambda d, t, i=i: progress(i, d, t)) if progress else None,
            )
            result = BatchResult(job, True, time.perf_counter() - t0)
        except (ExportCancelled, AnalysisCancelled):
            summary.cancelled = True
            break
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue con la siguiente canción
            result = BatchResult(job, False, time.perf_counter() - t0, str(exc))
        summary.results.append(result)
        if on_done:
            on_done(result)
    return summary
