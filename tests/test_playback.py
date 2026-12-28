"""Audio de la vista previa: diagnóstico y `musicviz check --require audio`.

Las pruebas no dependen de la tarjeta de sonido de la máquina: simulan sounddevice donde hace falta.
"""
import importlib.util

import numpy as np
from typer.testing import CliRunner

from musicviz.audio import playback
from musicviz.cli import app as cli_app


class _FakeSD:
    __version__ = "fake"

    def query_devices(self, kind=None):
        return {"name": "Altavoces de prueba"}


class PortAudioError(Exception):
    """Como sounddevice.PortAudioError: no hereda de OSError."""


def _raise(exc):
    def loader():
        raise exc

    return loader


def test_sounddevice_is_installed():
    """sounddevice es dependencia obligatoria: sin él la vista previa y la ventana GL no suenan."""
    assert importlib.util.find_spec("sounddevice") is not None


def test_audio_status_and_messages(monkeypatch):
    monkeypatch.setattr(playback, "load_sounddevice", lambda: _FakeSD())
    assert playback.audio_status() == (True, "sounddevice fake · salida: Altavoces de prueba")
    monkeypatch.setattr(playback, "load_sounddevice", _raise(ImportError("No module named 'sounddevice'")))
    assert playback.audio_status() == (False, "sounddevice no instalado (pip install sounddevice)")
    monkeypatch.setattr(playback, "load_sounddevice", _raise(OSError("PortAudio library not found")))
    assert playback.audio_status()[0] is False and "PortAudio" in playback.audio_status()[1]
    assert "falta el módulo" in playback.describe_error(ImportError("x"))
    assert "PortAudio" in playback.describe_error(OSError("PortAudio library not found"))
    assert "salida de sonido" in playback.describe_error(RuntimeError("Invalid device"))


def test_audio_status_survives_portaudio_init_failure(monkeypatch):
    """Regresión: sin servidor de sonido, importar sounddevice lanza PortAudioError (no OSError) y `check` se caía."""
    err = PortAudioError("Error initializing PortAudio: Unanticipated host error [PaErrorCode -9999]: 'PulseAudio_Initialize: Can't connect to server'")
    monkeypatch.setattr(playback, "load_sounddevice", _raise(err))
    ok, txt = playback.audio_status()
    assert ok is False and txt.startswith("el sistema de sonido no arranca")
    assert playback.describe_error(err) == "Reproduciendo sin audio: el sistema de sonido no arranca"
    res = CliRunner().invoke(cli_app, ["check"])
    assert res.exit_code == 0, res.output
    assert CliRunner().invoke(cli_app, ["check", "--require", "audio"]).exit_code == 1


def test_play_slices_from_start(monkeypatch):
    calls = []

    class Fake:
        def stop(self):
            calls.append("stop")

        def play(self, data, sr):
            calls.append((len(data), sr))

    monkeypatch.setattr(playback, "load_sounddevice", lambda: Fake())
    playback.play(np.zeros(1000, np.float32), 100, start_s=2.5)
    assert calls == ["stop", (750, 100)]


def test_check_require_audio(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: _FakeSD())
    assert runner.invoke(cli_app, ["check", "--require", "audio"]).exit_code == 0
    monkeypatch.setattr(playback, "load_sounddevice", _raise(ImportError("No module named 'sounddevice'")))
    res = runner.invoke(cli_app, ["check", "--require", "audio"])
    assert res.exit_code == 1 and "Faltan componentes obligatorios" in res.output


# --------------------------------------------------------------------------- audio estéreo desde el archivo
import shutil  # noqa: E402

import pytest  # noqa: E402

from musicviz.config import AudioConfig  # noqa: E402
from tests.fake_audio import FakeSD  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible")
SR44 = 44100


def _stereo_file(tmp_path, seconds=3.0):
    import soundfile as sf

    t = np.arange(int(SR44 * seconds)) / SR44
    left, right = 0.5 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)
    path = tmp_path / "estereo.wav"
    sf.write(path, np.stack([left, right], axis=1).astype(np.float32), SR44)
    return path, left, right


def _corr(a, b):
    n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


@needs_ffmpeg
def test_preview_plays_original_file_in_stereo_from_position(tmp_path, monkeypatch):
    path, left, right = _stereo_file(tmp_path)
    fake = FakeSD()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: fake)
    # el proyecto recorta el audio desde 0,5 s y 2 s de duración; la reproducción empieza en t = 0,5 de la línea de tiempo
    cfg = AudioConfig(file=str(path), start=0.5, duration=2.0)
    playback.play_audio(cfg, 0.5)
    try:
        assert fake.calls[-1] == ("stream", SR44, 2) and fake.streams[-1].started
        got = fake.streams[-1].pull(owner=playback._current)
        s0 = int(1.0 * SR44)  # posición en el archivo: 0,5 de recorte + 0,5 de la línea de tiempo
        assert abs(len(got) - 1.5 * SR44) <= 1024 + 1  # termina donde termina el recorte
        assert _corr(got[:SR44, 0], left[s0:s0 + SR44]) > 0.999  # canal izquierdo, a su volumen y en su sitio
        assert _corr(got[:SR44, 1], right[s0:s0 + SR44]) > 0.999  # el derecho es distinto: estéreo de verdad
        assert abs(np.abs(got[:SR44, 0]).max() - 0.5) < 0.02  # volumen original (no normalizado)
    finally:
        playback.stop()


@needs_ffmpeg
def test_stop_closes_ffmpeg_and_stream(tmp_path, monkeypatch):
    path, _, _ = _stereo_file(tmp_path)
    fake = FakeSD()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: fake)
    playback.play_audio(AudioConfig(file=str(path)), 0.0)
    stream, st = playback._current, fake.streams[-1]
    playback.stop()
    assert playback._current is None and st.stopped and st.closed and stream._proc.poll() is not None
    assert fake.calls[-1] == ("stop",)
    # una segunda reproducción cierra la anterior antes de empezar
    playback.play_audio(AudioConfig(file=str(path)), 0.0)
    first = playback._current
    playback.play_audio(AudioConfig(file=str(path)), 1.0)
    assert first._proc.poll() is not None and playback._current is not first
    playback.stop()


@needs_ffmpeg
def test_buffer_stays_small_for_long_files(tmp_path, monkeypatch):
    """El colchón no crece con la duración: ffmpeg espera mientras la tarjeta no pide más."""
    import time

    path, _, _ = _stereo_file(tmp_path, seconds=20.0)
    fake = FakeSD()
    stream = playback.FileStream(fake, shutil.which("ffmpeg"), path, max_buffer=0.5)
    try:
        time.sleep(1.5)  # más que el plazo de espera del lector: antes, al vencer, seguía leyendo
        assert len(stream._buf) <= int(0.5 * SR44) * 8 + (1 << 16)
    finally:
        stream.close()


def test_fallback_to_analysis_signal_without_ffmpeg(tmp_path, monkeypatch):
    from musicviz.utils import tools

    fake = FakeSD()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: fake)
    monkeypatch.setattr(tools, "find_tool", lambda name: None)
    wave = np.zeros(SR44 * 3, np.float32)
    playback.play_audio(AudioConfig(file=str(tmp_path / "no.wav")), 1.0, waveform=wave, sr=SR44)
    assert ("play", 2 * SR44, SR44) in fake.calls and not fake.streams
    # pasado el final del recorte no suena nada
    fake.calls.clear()
    playback.play_audio(AudioConfig(file="x.wav", duration=2.0), 2.5, waveform=wave, sr=SR44)
    assert not any(c[0] in ("play", "stream") for c in fake.calls)
