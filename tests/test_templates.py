"""Plantillas con logo, fondo y nombres (Trap Nation, NCS, Monstercat)."""
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from musicviz.config import ProjectConfig
from musicviz.templates import TEMPLATES, guess_artist_title, make_from_template, palette_from_image


@pytest.fixture
def images(tmp_path):
    logo = Image.new("RGB", (400, 400), (230, 30, 40))  # rojo con un círculo azul
    ImageDraw.Draw(logo).ellipse([100, 100, 300, 300], fill=(30, 80, 240))
    logo.save(tmp_path / "logo.png")
    bw = Image.new("RGB", (200, 200), (255, 255, 255))  # logo en blanco y negro
    ImageDraw.Draw(bw).rectangle([50, 50, 150, 150], fill=(0, 0, 0))
    bw.save(tmp_path / "bw.png")
    bg = Image.new("RGB", (800, 450), (20, 140, 60))
    bg.save(tmp_path / "bg.jpg")
    return {"logo": str(tmp_path / "logo.png"), "bw": str(tmp_path / "bw.png"), "bg": str(tmp_path / "bg.jpg")}


@pytest.fixture
def song(tmp_path, audio_cfg):
    path = tmp_path / "DJ Prueba - Mi Canción (Original Mix).wav"
    shutil.copy(audio_cfg.file, path)
    return str(path)


def test_guess_artist_title():
    assert guess_artist_title("C:/m/DJ Prueba - Mi Canción (Original Mix).mp3") == ("DJ Prueba", "Mi Canción (Original Mix)")
    assert guess_artist_title("pista_sin_guion.mp3") == ("", "pista sin guion")
    assert guess_artist_title("") == ("", "")


def test_palette_from_image(images):
    cols = palette_from_image(images["logo"])
    assert len(cols) == 2
    rgb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in cols]
    assert any(r > 200 and b < 120 for r, g, b in rgb) and any(b > 200 and r < 120 for r, g, b in rgb)  # rojo y azul
    assert palette_from_image(images["bw"]) == []  # sin color: la plantilla conserva el suyo
    assert palette_from_image("/no/existe.png") == []


@pytest.mark.parametrize("key", list(TEMPLATES))
def test_every_template_places_logo_background_and_names(key, images, song):
    p = make_from_template(key, song, logo=images["logo"], background=images["bg"])
    assert isinstance(p, ProjectConfig) and p.name == "DJ Prueba - Mi Canción (Original Mix)"
    assert p.background.type == "image" and p.background.image == images["bg"]
    logos = [layer for layer in p.layers if layer.type == "image"]
    assert len(logos) == 1 and logos[0].file == images["logo"]
    texts = " | ".join(layer.text for layer in p.layers if layer.type == "text").lower()
    assert "mi canción" in texts and "dj prueba" in texts
    if key in ("trap_nation", "ncs"):
        circle = next(layer for layer in p.layers if layer.type == "circle")
        logo = logos[0]
        assert logo.shape == "circle" and logo.position == circle.position
        assert 1.6 * circle.radius <= logo.size <= 2 * circle.radius  # cabe dentro del aro
        assert logo.pulse == circle.pulse  # late a la vez que el círculo
        assert p.layers.index(logo) > p.layers.index(circle)  # el logo va encima del espectro
    else:
        assert logos[0].shape == "square"


def test_template_colors_follow_the_logo(images, song):
    p = make_from_template("trap_nation", song, logo=images["logo"])
    waves = [layer for layer in p.layers if layer.type == "circle"]
    cols = palette_from_image(images["logo"])
    assert [w.colors for w in waves[:-1]] == [[cols[0]], [cols[1]]]  # las ondas de color, con los del logo
    assert waves[-1].colors == ["#ffffff"]  # la delantera sigue blanca
    plain = make_from_template("trap_nation", song, logo=images["logo"], match_colors=False)
    bw = make_from_template("trap_nation", song, logo=images["bw"])
    default = next(layer for layer in make_from_template("trap_nation", song).layers if layer.type == "circle").colors
    for proj in (plain, bw):
        assert next(layer for layer in proj.layers if layer.type == "circle").colors == default


def test_templates_without_images_keep_style_and_ncs_stops_hue_shift(images, song):
    p = make_from_template("ncs", song)
    assert p.background.type != "image" and not any(layer.type == "image" for layer in p.layers)
    assert next(e for e in p.effects if e.type == "color").hue_speed > 0
    with_logo = make_from_template("ncs", song, logo=images["logo"])
    assert next(e for e in with_logo.effects if e.type == "color").hue_speed == 0  # no recolorear el logo


def test_template_renders_logo_in_the_center(images, song):
    from musicviz.render.engine import analyze_project, make_scene

    p = make_from_template("trap_nation", song, logo=images["logo"], match_colors=False)
    p.effects = [e for e in p.effects if e.type not in ("shake", "chromatic")]  # imagen estable para comprobar píxeles
    feats = analyze_project(p, use_cache=False)
    sc = make_scene(p, feats, 320, 180)
    try:
        img = sc.render(30).astype(int)
    finally:
        sc.close()
    center = img[80:100, 150:170].reshape(-1, 3).mean(axis=0)
    assert center[2] > center[0] + 40, center  # el centro del logo es azul


def test_cli_init_with_template(images, song, tmp_path):
    from musicviz.cli import app

    out = tmp_path / "proyecto.yaml"
    res = CliRunner().invoke(app, ["init", str(out), "--audio", song, "--preset", "ncs", "--logo", images["logo"], "--fondo", images["bg"], "--titulo", "Otra"])
    assert res.exit_code == 0, res.output
    p = ProjectConfig.load(out)
    assert any(layer.type == "image" for layer in p.layers) and p.background.image == images["bg"]
    assert any("Otra" in layer.text for layer in p.layers if layer.type == "text")
    bad = CliRunner().invoke(app, ["init", str(tmp_path / "x.yaml"), "--audio", song, "--preset", "minimal", "--logo", images["logo"]])
    assert bad.exit_code == 1 and "plantillas" in bad.output.lower()


def test_trap_nation_spectrum_is_bass_focused_and_smooth(tmp_path):
    """El aro de Trap Nation reacciona sobre todo a graves y medios y se mueve suave (como en los videos del canal)."""
    import numpy as np

    from musicviz.audio.analysis import analyze
    from musicviz.presets import load_preset
    from tests.conftest import synth_track

    p = load_preset("trap_nation", "x.wav")
    assert p.audio.fmax <= 5000 and p.audio.spatial_smoothing >= 1.5
    wave = synth_track(duration=6.0)
    old = p.audio.model_copy(update={"fmin": 35, "fmax": 14000, "spatial_smoothing": 0.8, "tilt": 0.7})
    new_s = analyze(p.audio, fps=60.0, waveform=wave, sr=22050).spectrum
    old_s = analyze(old, fps=60.0, waveform=wave, sr=22050).spectrum
    jag = lambda s: np.abs(np.diff(s, axis=1)).mean()  # noqa: E731 - "dientes" entre barras vecinas
    assert jag(new_s) < 0.7 * jag(old_s)


def test_trap_nation_uses_layered_continuous_waves():
    """Trap Nation no usa barras: varias ondas continuas superpuestas, la blanca delante y más corta."""
    from musicviz.presets import load_preset

    p = load_preset("trap_nation", "x.wav")
    waves = [layer for layer in p.layers if layer.type == "circle"]
    assert len(waves) >= 3 and all(w.style == "filled" and w.mirror for w in waves)
    lengths = [w.length for w in waves]
    assert lengths == sorted(lengths, reverse=True) and max(lengths) <= 0.2  # de atrás (más larga) a delante
    assert waves[-1].colors == ["#ffffff"]
    assert len({w.pulse for w in waves}) == 1 and len({w.radius for w in waves}) == 1  # laten juntas


@pytest.mark.parametrize("style", ["ncs", "monstercat", "trap_nation"])
def test_style_spectrum_is_smooth_and_follows_the_kick(style, tmp_path):
    """Calibración de los estilos: la forma no tiene dientes de sierra ni tiembla, y late con el bombo."""
    import numpy as np
    import soundfile as sf

    from musicviz.audio.analysis import analyze
    from musicviz.presets import load_preset
    from tests.conftest import synth_track

    path = tmp_path / "beat.wav"
    sf.write(path, synth_track(duration=6.0), 22050)
    p = load_preset(style, str(path))
    f = analyze(p.audio, fps=30.0)
    sp = f.spectrum
    assert np.abs(np.diff(sp, axis=1)).mean() < 0.018, "dientes entre bandas vecinas"
    assert np.corrcoef(sp.mean(1), f.kick)[0, 1] > 0.3, "no sigue al bombo"
