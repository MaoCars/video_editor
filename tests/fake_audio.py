"""Tarjeta de sonido simulada para las pruebas: registra lo que se reproduce y entrega el audio de los streams."""
import time

import numpy as np


class CallbackStop(Exception):
    """Como sounddevice.CallbackStop."""


class FakeStream:
    def __init__(self, sd, samplerate, channels, callback):
        self.sd, self.samplerate, self.channels, self.callback = sd, samplerate, channels, callback
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def pull(self, owner=None, seconds=None, block=1024, timeout=20.0):
        """Pide audio como haría la tarjeta, hasta el final (CallbackStop) o `seconds`. Con `owner` (el FileStream)
        espera a que haya datos antes de cada bloque, para no simular cortes por ir más rápido que ffmpeg."""
        out, total, deadline = [], 0, time.time() + timeout
        while time.time() < deadline:
            if owner is not None:
                with owner._cond:
                    owner._cond.wait_for(lambda: len(owner._buf) >= block * owner._fb or owner._eof, timeout=2.0)
            buf = np.zeros((block, self.channels), np.float32)
            try:
                self.callback(buf, block, None, None)
            except CallbackStop:
                out.append(buf)
                break
            out.append(buf)
            total += block
            if seconds is not None and total >= seconds * self.samplerate:
                break
        return np.concatenate(out) if out else np.zeros((0, self.channels), np.float32)


class FakeSD:
    """Sustituto de sounddevice."""

    __version__ = "fake"
    CallbackStop = CallbackStop

    def __init__(self):
        self.calls = []
        self.streams = []

    def OutputStream(self, samplerate, channels, dtype, callback):  # noqa: N802 - mismo nombre que sounddevice
        assert dtype == "float32"
        st = FakeStream(self, samplerate, channels, callback)
        self.streams.append(st)
        self.calls.append(("stream", samplerate, channels))
        return st

    def play(self, data, sr):
        self.calls.append(("play", len(data), sr))

    def stop(self):
        self.calls.append(("stop",))

    def query_devices(self, kind=None):
        return {"name": "Altavoces de prueba"}

    def check_output_settings(self, samplerate=None):
        return None
