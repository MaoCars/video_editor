"""Render por lotes: un video por canción con el mismo diseño."""
import shutil
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from musicviz.batch import personalize_texts, plan_from_project, plan_from_template, run_batch
from musicviz.config import ProjectConfig, TextLayer
from musicviz.templates import make_from_template

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible")


@pytest.fixture
def songs(tmp_path, audio_cfg):
    folder = tmp_path / "canciones"
    folder.mkdir()
    out = []
    for name in ("Artista A - Primera.wav", "Artista B - Segunda.wav"):
        shutil.copy(audio_cfg.file, folder / name)
        out.append(str(folder / name))
    return out


def test_plan_from_template_names_and_outputs(songs, tmp_path):
    jobs = plan_from_template(songs, "trap_nation", out_dir=str(tmp_path / "videos"))
    assert [Path(j.output).name for j in jobs] == ["Artista A - Primera.mp4", "Artista B - Segunda.mp4"]
    assert [j.project.name for j in jobs] == ["Artista A - Primera", "Artista B - Segunda"]
    assert all(j.project.output.path == j.output for j in jobs)
    # misma canción dos veces (p. ej. en carpetas distintas): no se pisan los videos
    dup = plan_from_template([songs[0], songs[0]], "ncs", out_dir=str(tmp_path / "v"))
    assert dup[0].output != dup[1].output and dup[1].output.endswith("(2).mp4")


def test_personalize_texts_replaces_names_and_placeholders(songs):
    base = make_from_template("monstercat", songs[0])  # título «PRIMERA» en mayúsculas, artista «Artista A» tal cual
    base.layers.append(TextLayer(type="text", text="Escucha {titulo} de {artista} ({archivo})"))
    p = personalize_texts(base, songs[1], previous_song=songs[0])
    texts = [layer.text for layer in p.layers if layer.type == "text"]
    assert "SEGUNDA" in texts and "Artista B" in texts and "PRIMERA" not in texts  # se respeta cómo estaba escrito
    assert "Escucha Segunda de Artista B (Artista B - Segunda)" in texts
    assert p.name == "Artista B - Segunda"


def test_plan_from_project_renders_whole_songs(songs, tmp_path):
    base = make_from_template("trap_nation", songs[0])
    base.audio.start, base.audio.duration = 10.0, 5.0
    base.output.path = str(tmp_path / "x.mov")
    jobs = plan_from_project(songs, base, out_dir=str(tmp_path / "o"))
    assert all(j.project.audio.start == 0 and j.project.audio.duration is None for j in jobs)
    assert [j.project.audio.file for j in jobs] == songs
    assert all(j.output.endswith(".mov") for j in jobs)  # conserva el formato del proyecto
    assert "ARTISTA B - SEGUNDA" in [layer.text.upper() for layer in jobs[1].project.layers if layer.type == "text"]


@needs_ffmpeg
def test_run_batch_continues_after_a_failure_and_can_cancel(songs, tmp_path):
    bad = Path(songs[0]).with_name("Roto - Archivo.wav")
    bad.write_bytes(b"esto no es audio")
    jobs = plan_from_template([songs[0], str(bad), songs[1]], "ncs", out_dir=str(tmp_path / "out"))
    for j in jobs:
        j.project.output.fps = 15
        j.project.audio.duration = 1.0
    seen = []
    summary = run_batch(jobs, scale=0.1, on_start=lambda i, job: seen.append(i), on_done=lambda r: None)
    assert seen == [0, 1, 2]
    assert [r.ok for r in summary.results] == [True, False, True] and not summary.cancelled
    assert Path(jobs[0].output).is_file() and Path(jobs[2].output).is_file() and not Path(jobs[1].output).exists()
    cancel = threading.Event()
    cancel.set()
    again = run_batch(jobs, scale=0.1, cancel=cancel)
    assert again.cancelled and again.results == []


@needs_ffmpeg
def test_cli_batch(songs, tmp_path):
    from musicviz.cli import app

    logo = tmp_path / "logo.png"
    from PIL import Image

    Image.new("RGB", (64, 64), (200, 40, 40)).save(logo)
    out = tmp_path / "videos"
    res = CliRunner().invoke(app, ["batch", *songs, "--plantilla", "trap_nation", "--logo", str(logo), "--salida", str(out), "--scale", "0.1"])
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in out.iterdir()) == ["Artista A - Primera.mp4", "Artista B - Segunda.mp4"]
    both = CliRunner().invoke(app, ["batch", *songs])
    assert both.exit_code == 1 and "--template" in both.output
    # el comodín lo expande musicviz (en Windows la consola no lo hace)
    pattern = str(Path(songs[0]).parent / "*.wav")
    globbed = CliRunner().invoke(app, ["batch", pattern, "--plantilla", "ncs", "--salida", str(tmp_path / "g"), "--scale", "0.1"])
    assert globbed.exit_code == 0, globbed.output
    assert len(list((tmp_path / "g").iterdir())) == 2
