"""El video de fondo llega de ffmpeg ya encajado al lienzo, con la misma geometría que fit_image."""
import shutil
import subprocess

import numpy as np
import pytest

from musicviz.layers.background import VideoSource
from musicviz.utils.imaging import fit_image

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible")


@pytest.fixture(scope="module")
def wide_clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "wide.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x240:r=30:d=1", "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


@pytest.mark.parametrize("mode,focus", [("cover", (0.5, 0.5)), ("cover", (0.0, 0.0)), ("cover", (1.0, 1.0)), ("contain", (0.5, 0.5)), ("stretch", (0.5, 0.5))])
def test_ffmpeg_fit_matches_python_fit(wide_clip, mode, focus):
    raw = VideoSource(wide_clip)
    fitted = VideoSource(wide_clip, fit=(320, 180, mode, focus))
    try:
        want = fit_image(raw.frame_at(0.5, True), 320, 180, mode, focus).astype(int)
        got = fitted.frame_at(0.5, True)
        assert got.shape == (180, 320, 3) and fitted._frame_bytes == 320 * 180 * 3
        assert np.abs(got.astype(int) - want).mean() < 4  # mismo encuadre; sólo cambia el filtro de escalado
    finally:
        raw.release()
        fitted.release()


def test_background_uses_fitted_video(wide_clip, audio_cfg, features):
    from musicviz.config import BackgroundConfig
    from musicviz.layers.background import Background
    from musicviz.render.canvas import RenderContext

    bg = Background(BackgroundConfig(type="video", video=wide_clip, focus=(0.2, 0.5)))
    bg.prepare(RenderContext(width=160, height=90, fps=30.0, n_frames=features.n_frames), features)
    try:
        assert (bg.video.out_width, bg.video.out_height) == (160, 90)  # nada de pasar el video entero por la tubería
        assert bg.source_u8(features.frame(3)).shape == (90, 160, 3)
    finally:
        bg.close()
