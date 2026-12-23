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
