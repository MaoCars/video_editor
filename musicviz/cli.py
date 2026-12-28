"""Interfaz de línea de comandos de musicviz."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from . import __version__
from .config import ProjectConfig

app = typer.Typer(add_completion=False, help="Generador de videos music visualizer (espectros, partículas, glitch).", no_args_is_help=True)
console = Console()


def _load_project(path: Path) -> ProjectConfig:
    try:
        return ProjectConfig.load(path)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Error en el proyecto {path}:[/red]\n{exc}")
        raise typer.Exit(2)


def _analyze(project: ProjectConfig):
    from .render.engine import analyze_project

    with console.status("Analizando audio...") as status:
        t0 = time.perf_counter()
        features = analyze_project(project, progress=lambda f: status.update(f"Analizando audio... {100 * f:.0f} %"))
    console.print(f"Audio: {project.audio.file}  ·  {features.duration:.1f}s  ·  {features.n_frames} frames @ {features.fps:g} fps  ·  BPM≈{features.bpm:.0f}  ·  beats={int(features.beats.sum())}  ·  kicks={int(features.kick_onsets.sum())}  ({time.perf_counter() - t0:.1f}s)")
    return features


def _version_callback(value: bool):
    if value:
        console.print(f"musicviz {__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(version: bool = typer.Option(False, "--version", help="Muestra la versión y sale.", callback=_version_callback, is_eager=True)):
    pass


@app.command()
def presets():
    """Lista los presets de estilo disponibles."""
    from .presets import preset_description, preset_names

    table = Table(title="Presets")
    table.add_column("Nombre", style="cyan")
    table.add_column("Descripción")
    for name in preset_names():
        table.add_row(name, preset_description(name))
    console.print(table)


@app.command()
def init(
    project: Path = typer.Argument(..., help="Ruta del archivo YAML de proyecto a crear."),
    audio: Path = typer.Option(..., "--audio", "-a", help="Archivo de audio (mp3, wav, flac, ogg, m4a...)."),
    preset: str = typer.Option("trap_nation", "--preset", "-p", help="Preset base (ver `musicviz presets`)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Ruta del video de salida."),
    logo: Optional[Path] = typer.Option(None, "--logo", help="Plantilla: logo del artista o portada (trap_nation, ncs, monstercat)."),
    background: Optional[Path] = typer.Option(None, "--background", "--fondo", help="Plantilla: imagen de fondo."),
    artist: Optional[str] = typer.Option(None, "--artist", "--artista", help="Plantilla: nombre del artista (por defecto, del nombre del audio)."),
    title: Optional[str] = typer.Option(None, "--title", "--titulo", help="Plantilla: título de la canción (por defecto, del nombre del audio)."),
    match_colors: bool = typer.Option(True, "--match-colors/--no-match-colors", help="Plantilla: tomar los colores del logo."),
    force: bool = typer.Option(False, "--force", help="Sobrescribe si el proyecto ya existe."),
):
    """Crea un proyecto YAML a partir de un preset. Con --logo/--background/--artist/--title usa la plantilla del
    estilo (trap_nation, ncs, monstercat), que coloca las imágenes y los textos por ti."""
    from .presets import load_preset, preset_yaml

    if project.exists() and not force:
        console.print(f"[red]{project} ya existe. Usa --force para sobrescribir.[/red]")
        raise typer.Exit(1)
    audio_str = str(audio)
    out_str = str(output) if output else f"{Path(audio).stem}_{preset}.mp4"
    use_template = any(v is not None for v in (logo, background, artist, title))
    if use_template:
        from .templates import TEMPLATES, make_from_template

        if preset not in TEMPLATES:
            console.print(f"[red]Las plantillas con logo y fondo son: {', '.join(TEMPLATES)} (pediste {preset!r}).[/red]")
            raise typer.Exit(1)
        for label, path in (("logo", logo), ("fondo", background)):
            if path is not None and not path.is_file():
                console.print(f"[red]No existe el archivo de {label}: {path}[/red]")
                raise typer.Exit(1)
        cfg = make_from_template(
            preset, audio_str, logo=str(logo) if logo else None, background=str(background) if background else None,
            artist=artist, title=title, match_colors=match_colors, output=out_str,
        )
        cfg.save(project)
    else:
        try:
            load_preset(preset, audio_str, out_str)  # valida
        except KeyError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1)
        project.write_text(preset_yaml(preset, audio_str, out_str), encoding="utf-8")
    console.print(f"[green]Proyecto creado:[/green] {project}\nEdítalo y luego ejecuta: [cyan]musicviz render {project}[/cyan]")


@app.command()
def analyze(audio: Path = typer.Argument(..., help="Archivo de audio."), fps: int = typer.Option(60, help="FPS de referencia.")):
    """Analiza un archivo de audio: duración, BPM estimado, beats y kicks detectados."""
    from .audio.analysis import analyze as analyze_audio
    from .config import AudioConfig

    cfg = AudioConfig(file=str(audio))
    with console.status("Analizando..."):
        f = analyze_audio(cfg, fps=float(fps))
    table = Table(title=str(audio))
    table.add_column("Métrica")
    table.add_column("Valor", justify="right")
    table.add_row("Duración", f"{f.duration:.2f} s")
    table.add_row("BPM estimado", f"{f.bpm:.1f}")
    table.add_row("Beats detectados", str(int(f.beats.sum())))
    table.add_row("Kicks (graves)", str(int(f.kick_onsets.sum())))
    table.add_row("Frames @ fps", f"{f.n_frames} @ {fps}")
    table.add_row("Pico de 'drop'", f"{float(f.drop.max()):.2f} en {float(f.drop.argmax() / fps):.1f} s")
    console.print(table)


@app.command()
def render(
    project: Path = typer.Argument(..., help="Archivo YAML del proyecto."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Sobrescribe la ruta de salida."),
    scale: float = typer.Option(1.0, "--scale", "-s", min=0.05, max=2.0, help="Factor de resolución (0.5 = vista rápida)."),
    start: float = typer.Option(0.0, "--start", help="Segundo inicial del clip a renderizar."),
    duration: Optional[float] = typer.Option(None, "--duration", "-d", help="Duración del clip (segundos). Por defecto toda la canción."),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", help="Procesos en paralelo (sólo backend CPU; por defecto automático)."),
    backend: Optional[str] = typer.Option(None, "--backend", "-b", help="Motor de dibujo: gpu, cpu o auto (sobrescribe el del proyecto)."),
):
    """Renderiza el video completo (o un fragmento) y lo codifica con ffmpeg."""
    from .render.engine import resolve_backend
    from .render.exporter import ExportError, export_video

    cfg = _load_project(project)
    if backend:
        cfg.output.backend = backend  # type: ignore[assignment]
    console.print(f"Motor de dibujo: [cyan]{resolve_backend(cfg.output.backend)}[/cyan]")
    features = _analyze(cfg)
    try:
        with Progress(TextColumn("[bold blue]Render"), BarColumn(), TextColumn("{task.completed}/{task.total} frames"), TimeElapsedColumn(), TimeRemainingColumn(), console=console) as bar:
            task = bar.add_task("render", total=features.n_frames)

            def on_progress(done: int, total: int) -> None:
                bar.update(task, completed=done, total=total)

            result = export_video(cfg, features, output=output, scale=scale, start=start, duration=duration, workers=workers, progress=on_progress)
    except ExportError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Listo:[/green] {result.path}  ·  {result.width}x{result.height}  ·  {result.codec}  ·  {result.frames} frames en {result.seconds:.1f}s ({result.fps_rendered:.1f} fps de render)")


@app.command()
def batch(
    songs: list[str] = typer.Argument(..., help="Canciones a renderizar (una o varias; admite comodines como *.mp3)."),
    template: Optional[str] = typer.Option(None, "--template", "--plantilla", "-t", help="Plantilla: trap_nation, ncs o monstercat."),
    project: Optional[Path] = typer.Option(None, "--project", "--proyecto", "-p", help="O usar el diseño de este proyecto YAML."),
    logo: Optional[Path] = typer.Option(None, "--logo", help="Plantilla: logo o portada para todos los videos."),
    background: Optional[Path] = typer.Option(None, "--background", "--fondo", help="Plantilla: imagen de fondo para todos."),
    match_colors: bool = typer.Option(True, "--match-colors/--no-match-colors", help="Plantilla: colores a partir del logo."),
    out_dir: Optional[Path] = typer.Option(None, "--out", "--salida", "-o", help="Carpeta de los videos (por defecto, la de cada canción)."),
    scale: float = typer.Option(1.0, "--scale", "-s", min=0.05, max=2.0, help="Factor de resolución."),
):
    """Renderiza un video por canción con el mismo diseño (plantilla o proyecto). El artista y el título salen del
    nombre de cada archivo («Artista - Título.mp3»)."""
    from .batch import plan_from_project, plan_from_template, run_batch
    from .templates import TEMPLATES

    import glob

    if (template is None) == (project is None):
        console.print("[red]Indica --template (trap_nation, ncs, monstercat) o --project proyecto.yaml, uno de los dos.[/red]")
        raise typer.Exit(1)
    # En Windows ni cmd ni PowerShell expanden *.mp3 al llamar a un programa: se expande aquí
    expanded: list[Path] = []
    for s in songs:
        matches = sorted(glob.glob(s)) if any(c in s for c in "*?[") and not Path(s).exists() else [s]
        expanded += [Path(m) for m in matches] or [Path(s)]
    songs = expanded
    missing = [str(s) for s in songs if not s.is_file()]
    if missing:
        console.print(f"[red]No existen: {', '.join(missing)}[/red]")
        raise typer.Exit(1)
    if template is not None and template not in TEMPLATES:
        console.print(f"[red]Plantilla desconocida: {template}. Disponibles: {', '.join(TEMPLATES)}[/red]")
        raise typer.Exit(1)
    folder = str(out_dir) if out_dir else None
    if template is not None:
        jobs = plan_from_template([str(s) for s in songs], template, logo=str(logo) if logo else None,
                                  background=str(background) if background else None, match_colors=match_colors, out_dir=folder)
    else:
        jobs = plan_from_project([str(s) for s in songs], _load_project(project), out_dir=folder)
    n = len(jobs)
    with Progress(TextColumn("[bold blue]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total} frames"),
                  TimeElapsedColumn(), TimeRemainingColumn(), console=console) as bar:
        task = bar.add_task("lote", total=1)

        def started(i, job):
            bar.update(task, description=f"{i + 1}/{n} {job.label[:40]}", completed=0, total=1)

        def progressed(i, done, total):
            bar.update(task, completed=done, total=total)

        def finished(r):
            if r.ok:
                bar.console.print(f"[green]✓[/green] {r.job.output}  ({r.seconds:.0f} s)")
            else:
                bar.console.print(f"[red]✗ {r.job.label}: {r.error}[/red]")

        summary = run_batch(jobs, scale=scale, on_start=started, progress=progressed, on_done=finished)
    console.print(f"Lote terminado: {len(summary.done)} de {n} videos" + (f", {len(summary.failed)} con error" if summary.failed else ""))
    if summary.failed:
        raise typer.Exit(1)


@app.command()
def snapshot(
    project: Path = typer.Argument(..., help="Archivo YAML del proyecto."),
    time_s: float = typer.Option(30.0, "--time", "-t", help="Instante (segundos) a capturar."),
    output: Path = typer.Option(Path("snapshot.png"), "--output", "-o", help="Imagen PNG de salida."),
    scale: float = typer.Option(1.0, "--scale", "-s", min=0.05, max=2.0),
):
    """Guarda un solo frame como imagen para ajustar el diseño sin renderizar todo."""
    from .render.engine import render_frame_image
    from .utils.imaging import save_image

    cfg = _load_project(project)
    features = _analyze(cfg)
    img = render_frame_image(cfg, features, time_s, scale)
    save_image(output, img)  # PNG con transparencia si el proyecto es transparente
    console.print(f"[green]Frame guardado:[/green] {output}" + (" (con canal alfa)" if img.shape[2] == 4 else ""))


@app.command()
def preview(
    project: Path = typer.Argument(..., help="Archivo YAML del proyecto."),
    scale: float = typer.Option(0.5, "--scale", "-s", min=0.1, max=1.0, help="Resolución de la vista previa clásica (Tk)."),
    start: float = typer.Option(0.0, "--start", help="Segundo inicial."),
    no_audio: bool = typer.Option(False, "--no-audio", help="No reproducir audio (requiere `pip install sounddevice`)."),
    classic: bool = typer.Option(False, "--classic", help="Usar la vista previa clásica en Tkinter (CPU, escalada) en vez de la ventana OpenGL."),
):
    """Reproduce el proyecto en una ventana OpenGL a resolución completa (ESC salir, ESPACIO pausa, ←/→ ±5 s, F pantalla completa)."""
    cfg = _load_project(project)
    features = _analyze(cfg)
    if not classic:
        from .render.player import player_available, run_player

        # No se comprueba la GPU con un contexto aparte antes de abrir la ventana: con Mesa, crear un
        # contexto EGL y después uno GLX en el mismo proceso falla. La ventana ya prueba OpenGL 3.3.
        if player_available():
            try:
                run_player(cfg, features, start=start, with_audio=not no_audio)
                return
            except RuntimeError as exc:
                console.print(f"[yellow]Ventana OpenGL no disponible ({exc}); usando la vista previa clásica.[/]")
    from .render.preview import preview as run_preview

    run_preview(cfg, features, scale=scale, start=start, with_audio=not no_audio)


@app.command()
def sections(
    audio: Path = typer.Argument(..., help="Archivo de audio (o proyecto .yaml)."),
    fps: int = typer.Option(60, help="FPS de referencia."),
    min_length: float = typer.Option(6.0, "--min-length", help="Duración mínima de una sección (s)."),
):
    """Detecta las secciones (calm / build / drop) de una canción y las imprime en YAML para pegarlas en el proyecto."""
    import yaml

    from .audio.analysis import analyze as analyze_audio
    from .config import AudioConfig, AutoSectionsConfig
    from .render.sections import detect_sections

    if audio.suffix.lower() in (".yaml", ".yml"):
        cfg = _load_project(audio)
        audio_cfg, fps_val, auto = cfg.audio, cfg.output.fps, cfg.auto_sections.model_copy(update={"min_length": min_length})
    else:
        audio_cfg, fps_val, auto = AudioConfig(file=str(audio)), fps, AutoSectionsConfig(min_length=min_length)
    with console.status("Analizando..."):
        f = analyze_audio(audio_cfg, fps=float(fps_val))
    found = detect_sections(f, auto)
    table = Table(title=f"Secciones detectadas ({len(found)})")
    table.add_column("#")
    table.add_column("Tipo")
    table.add_column("Inicio", justify="right")
    table.add_column("Fin", justify="right")
    table.add_column("Duración", justify="right")
    for i, sec in enumerate(found, 1):
        table.add_row(str(i), sec.name, f"{sec.start:.1f}s", f"{sec.end:.1f}s", f"{(sec.end or 0) - sec.start:.1f}s")
    console.print(table)
    console.print("\nPega esto en tu proyecto (o usa `sections: auto`):\n")
    data = {"sections": [sec.model_dump(mode="json", exclude_none=True) for sec in found]}
    console.print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), highlight=False)


@app.command(name="cache")
def cache_cmd(clear: bool = typer.Option(False, "--clear", help="Borra la caché de análisis de audio.")):
    """Muestra (o borra) la caché de análisis de audio que acelera la apertura de proyectos."""
    from .audio import cache

    d = cache.cache_dir()
    if clear:
        n = cache.clear()
        console.print(f"Caché borrada: {n} archivos en {d}")
        return
    files = list(d.glob("*.npz")) if d.is_dir() else []
    size = sum(f.stat().st_size for f in files) / 1048576
    console.print(f"Caché de análisis: {d}\n{len(files)} canciones · {size:.1f} MB de {cache.max_bytes() / 1048576:.0f} MB como máximo  (musicviz cache --clear para vaciarla)")


@app.command()
def fonts(filter: Optional[str] = typer.Argument(None, help="Texto para filtrar por nombre.")):
    """Lista las fuentes del sistema que puedes usar en las capas de texto (campo `font`)."""
    from .layers.text import available_fonts

    table = Table(title="Fuentes disponibles")
    table.add_column("Nombre (usar en font:)", style="cyan")
    table.add_column("Archivo")
    for name, path in available_fonts().items():
        if filter and filter.lower() not in name.lower():
            continue
        table.add_row(name, path)
    console.print(table)


@app.command()
def gui(project: Optional[Path] = typer.Argument(None, help="Proyecto YAML a abrir (opcional).")):
    """Abre la interfaz gráfica."""
    try:
        from .gui.app import main as gui_main
    except ImportError as exc:
        console.print(f"[red]No se pudo cargar la interfaz gráfica (¿falta tkinter?): {exc}[/red]")
        raise typer.Exit(1)
    gui_main([str(project)] if project else [])


@app.command()
def check(
    require: Optional[list[str]] = typer.Option(
        None, "--require", help="Falla (código 1) si falta este componente: audio, glfw. Se puede repetir."
    ),
):
    """Comprueba ffmpeg, encoders (NVENC), GPU, audio de la vista previa y CPUs disponibles."""
    import os

    from .render.exporter import ExportError, available_encoders, encoder_works, ffmpeg_path

    table = Table(title="Entorno")
    table.add_column("Componente")
    table.add_column("Estado")
    table.add_row("Python", sys.version.split()[0])
    table.add_row("CPUs", str(os.cpu_count()))
    try:
        table.add_row("ffmpeg", ffmpeg_path())
        for enc in ("h264_nvenc", "hevc_nvenc", "libx264", "libx265"):
            if enc in available_encoders():
                ok = encoder_works(enc)
                table.add_row(enc, "[green]funciona[/green]" if ok else "[yellow]listado pero no funciona (¿sin GPU NVIDIA / drivers?)[/yellow]")
            else:
                table.add_row(enc, "[red]no disponible[/red]")
    except ExportError as exc:
        table.add_row("ffmpeg", f"[red]{exc}[/red]")
    from .render.gpu import gpu_info

    table.add_row("GPU (OpenGL)", gpu_info())
    from .render.player import player_available

    table.add_row("Ventana OpenGL (glfw)", "instalado" if player_available() else "[yellow]no instalado (pip install glfw)[/yellow]")
    from .utils.imaging import cv2

    if cv2 is not None:
        table.add_row("Backend CPU (OpenCV)", cv2.__version__)
    else:
        table.add_row("Backend CPU (OpenCV)", "[yellow]no instalado: sólo render por GPU (pip install opencv-python-headless)[/yellow]")
    from .audio.playback import audio_status

    audio_ok, audio_txt = audio_status()
    table.add_row("Audio de la vista previa", audio_txt if audio_ok else f"[red]{audio_txt}[/red]")
    console.print(table)
    missing = []
    for req in require or []:
        if req == "audio" and not audio_ok:
            missing.append("audio (sounddevice + PortAudio)")
        elif req == "glfw" and not player_available():
            missing.append("glfw (ventana OpenGL)")
        elif req not in ("audio", "glfw"):
            raise typer.BadParameter(f"--require: valor desconocido {req!r} (usa audio o glfw)")
    if missing:
        console.print(f"[red]Faltan componentes obligatorios: {', '.join(missing)}[/red]")
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
