"""Reconstrucción incremental de la escena (interfaz): mismo resultado que una escena nueva, y reutiliza lo que no cambió."""
import shutil
import subprocess

import numpy as np
import pytest

from musicviz.config import ProjectConfig
from musicviz.render.engine import PreparedCache, make_scene
from musicviz.render.gpu import gpu_available

pytestmark = pytest.mark.skipif(not gpu_available(), reason="sin contexto OpenGL disponible")

W, H = 320, 180


def _project(audio_cfg, **extra):
    data = {"audio": audio_cfg.model_dump(), "output": {"width": W, "height": H, "fps": 30}}
    data.update(extra)
    return ProjectConfig.model_validate(data)


@pytest.fixture
def clip(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg no disponible")
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=30:d=2", "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


LAYERS = [
    {"type": "bars", "glow": 0.3},
    {"type": "particles", "count": 40, "burst": 20},
    {"type": "text", "text": "HOLA", "size": 0.12, "position": [0.5, 0.2]},
    {"type": "circle", "glow": 0.2, "radius": 0.12},
]
EFFECTS = [{"type": "bloom"}, {"type": "vignette"}, {"type": "glitch", "trigger": "always"}]


def _fresh(project, features, idx):
    sc = make_scene(project, features, W, H, "gpu")
    try:
        return [sc.render(i) for i in idx]
    finally:
        sc.close()


def test_incremental_edits_match_fresh_scene(audio_cfg, features, clip):
    from musicviz.render.gpu.scene import GpuResources

    cache, gpu = PreparedCache(), GpuResources()
    idx = [0, 5, 31, 60]
    project = _project(audio_cfg, background={"type": "video", "video": clip, "pulse": 0.1}, layers=LAYERS, effects=EFFECTS)
    edits = [
        lambda p: setattr(p.layers[2], "text", "ADIÓS"),       # cambia el texto
        lambda p: setattr(p.layers[0], "opacity", 0.5),        # cambia una capa
        lambda p: p.effects.pop(1),                            # quita un efecto
        lambda p: setattr(p.background, "darken", 0.4),        # cambia el fondo (video)
        lambda p: setattr(p.output, "transparent", True),      # cambia la salida
    ]
    prev = None
    try:
        for step in [None, *edits]:
            if step is not None:
                project = project.model_copy(deep=True)
                step(project)
            if prev is not None:
                prev.close()
            cache.begin()
            sc = make_scene(project, features, W, H, "gpu", cache=cache, gpu=gpu)
            cache.end()
            got = [sc.render(i) for i in idx]
            want = _fresh(project, features, idx)
            assert all(np.array_equal(a, b) for a, b in zip(got, want)), f"difiere tras el paso {step}"
            prev = sc
        assert cache.hits >= 10  # las capas que no se tocaron se reutilizaron
        assert len(gpu) == 1      # un solo juego de shaders y framebuffers para todas las escenas
    finally:
        if prev is not None:
            prev.close()
        cache.clear()
        gpu.release()


def test_cache_reuses_untouched_layers_and_releases_the_rest(audio_cfg, features, clip):
    cache = PreparedCache(keep=1)
    project = _project(audio_cfg, background={"type": "video", "video": clip}, layers=LAYERS, effects=EFFECTS)
    cache.begin()
    a = make_scene(project, features, W, H, "gpu", cache=cache)
    cache.end()
    edited = project.model_copy(deep=True)
    edited.layers[2].text = "OTRO"
    a.close()  # con caché, cerrar la escena no cierra el video del fondo
    assert a.background.video is not None
    cache.begin()
    b = make_scene(edited, features, W, H, "gpu", cache=cache)
    cache.end()
    try:
        assert b.background is a.background                    # fondo reutilizado (con su video abierto)
        assert b.layers[1] is a.layers[1]                      # partículas: no se vuelven a simular
        assert b.layers[2] is not a.layers[2]                  # el texto editado sí se rehace
        assert b.render(10).shape == (H, W, 3)
        # cambiar de fondo libera el anterior y su decodificador de video
        old_bg = b.background
        no_video = edited.model_copy(deep=True)
        no_video.background.type = "gradient"
        b.close()
        cache.begin()
        c = make_scene(no_video, features, W, H, "gpu", cache=cache)
        cache.end()
        assert c.background is not old_bg and old_bg.video is None
        c.close()
    finally:
        cache.clear()


def test_duplicate_layers_get_their_own_objects(audio_cfg, features):
    cache = PreparedCache()
    layer = {"type": "particles", "count": 10}
    project = _project(audio_cfg, layers=[layer, layer])
    cache.begin()
    sc = make_scene(project, features, W, H, "gpu", cache=cache)
    cache.end()
    try:
        assert sc.layers[0] is not sc.layers[1]
    finally:
        sc.close()
        cache.clear()


def test_gpu_resources_keep_at_most_two_sizes(audio_cfg, features):
    from musicviz.render.gpu.scene import GpuResources

    gpu = GpuResources()
    project = _project(audio_cfg, layers=[{"type": "bars"}])
    try:
        progs = None
        for w, h in [(320, 180), (160, 90), (320, 180), (640, 360)]:
            sc = make_scene(project, features, w, h, "gpu", gpu=gpu)
            assert sc.render(5).shape == (h, w, 3)
            if (w, h) == (320, 180):
                progs = progs or sc.p_shapes
                assert sc.p_shapes is progs  # mismos shaders compilados al volver a este tamaño
            sc.close()
        assert len(gpu) == 2
    finally:
        gpu.release()


def test_cache_keeps_quick_and_full_preview_sizes(audio_cfg, features):
    """Al arrastrar se alterna entre vista rápida y completa: con keep=2 ninguna de las dos se vuelve a preparar."""
    cache = PreparedCache()
    project = _project(audio_cfg, layers=[{"type": "particles", "count": 30}, {"type": "bars"}])
    sizes = [(320, 180), (96, 54), (320, 180), (96, 54), (320, 180)]
    for w, h in sizes:
        cache.begin()
        sc = make_scene(project, features, w, h, "gpu", cache=cache)
        cache.end()
        sc.close()
    try:
        assert cache.misses == 6  # fondo + 2 capas, una vez por tamaño
        assert cache.hits == 9
    finally:
        cache.clear()
