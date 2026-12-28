"""Audio de la vista previa (sounddevice + PortAudio): disponibilidad y mensajes claros cuando falla.

La vista previa suena con el archivo original (estéreo, a su volumen real), leído con ffmpeg a medida que
suena desde la posición pedida: no hace falta tener la canción decodificada en memoria, ni siquiera una
mezcla de una hora. Sin ffmpeg se reproduce la señal mono del análisis, como antes.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Optional

import numpy as np

SAMPLE_RATE = 44100
CHANNELS = 2
_current: Optional["FileStream"] = None  # lo que suena ahora (stop() lo cierra)
_current_lock = threading.Lock()


def load_sounddevice():
    """Devuelve el módulo sounddevice. Lanza ImportError si no está instalado, OSError si falta la librería
    PortAudio, o sounddevice.PortAudioError si PortAudio no puede arrancar (p. ej. sin servidor de sonido)."""
    import sounddevice as sd  # noqa: PLC0415 - import diferido: carga una DLL/so al importarse

    return sd


def audio_status() -> tuple[bool, str]:
    """(hay audio, descripción) para `musicviz check` y el diálogo de entorno."""
    try:
        sd = load_sounddevice()
    except ImportError:
        return False, "sounddevice no instalado (pip install sounddevice)"
    except OSError as exc:  # sounddevice instalado pero sin la librería PortAudio
        return False, f"falta la librería de audio PortAudio: {exc}"
    except Exception as exc:  # noqa: BLE001 - PortAudioError al importar: el sistema de sonido no arranca
        return False, f"el sistema de sonido no arranca: {' '.join(str(exc).split())}"
    try:
        dev = sd.query_devices(kind="output")
        return True, f"sounddevice {sd.__version__} · salida: {dev['name']}"
    except Exception as exc:  # noqa: BLE001 - p. ej. sin tarjeta de sonido o en un servidor
        return True, f"sounddevice {sd.__version__} · sin dispositivo de salida ({exc})"


def describe_error(exc: BaseException) -> str:
    """Mensaje para la barra de estado cuando no se puede reproducir el audio de la vista previa."""
    if isinstance(exc, ImportError):
        return "Reproduciendo sin audio: falta el módulo sounddevice (pip install sounddevice)"
    if isinstance(exc, OSError) and "portaudio" in str(exc).lower():
        return "Reproduciendo sin audio: falta la librería de audio PortAudio"
    if "initializing portaudio" in str(exc).lower():
        return "Reproduciendo sin audio: el sistema de sonido no arranca"
    return f"Reproduciendo sin audio: no se pudo abrir la salida de sonido ({exc})"


class FileStream:
    """Reproduce un archivo de audio con ffmpeg leyéndolo a medida que suena.

    Un hilo lee de ffmpeg y mantiene unos segundos de colchón (ffmpeg se queda esperando si va sobrado), y la
    tarjeta de sonido toma de ese colchón. El constructor espera a tener `prebuffer` segundos antes de empezar,
    para que el sonido arranque a la vez que la imagen.
    """

    def __init__(self, sd, ffmpeg: str, path: str | Path, offset: float = 0.0, duration: Optional[float] = None,
                 sr: int = SAMPLE_RATE, channels: int = CHANNELS, prebuffer: float = 0.3, max_buffer: float = 3.0):
        from ..utils.tools import no_console

        self._sd = sd
        self._fb = 4 * channels  # bytes por frame (float32 por canal)
        self._max = int(max_buffer * sr) * self._fb
        self._buf = bytearray()
        self._cond = threading.Condition()
        self._eof = False
        self._closed = False
        self._stream = None
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if offset > 0:
            cmd += ["-ss", f"{offset:.6f}"]
        cmd += ["-i", str(path)]
        if duration is not None:
            cmd += ["-t", f"{max(duration, 0.0):.6f}"]
        cmd += ["-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, bufsize=0, **no_console())
        self._reader = threading.Thread(target=self._read, name="musicviz-audio", daemon=True)
        self._reader.start()
        try:
            need = int(prebuffer * sr) * self._fb
            with self._cond:
                self._cond.wait_for(lambda: len(self._buf) >= need or self._eof, timeout=5.0)
                if not self._buf and self._eof:
                    raise RuntimeError("ffmpeg no pudo leer el audio")
            self._stream = sd.OutputStream(samplerate=sr, channels=channels, dtype="float32", callback=self._callback)
            self._stream.start()
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        try:
            out = self._proc.stdout
            while True:
                with self._cond:
                    # esperar (sin límite de tiempo) a que la tarjeta consuma: con wait_for(timeout=...) se seguía
                    # leyendo al vencer el plazo y el colchón crecía 64 KB cada medio segundo si nadie consumía
                    while not self._closed and len(self._buf) >= self._max:
                        self._cond.wait(0.5)
                    if self._closed:
                        return
                data = out.read(1 << 16)
                if not data:
                    return
                with self._cond:
                    self._buf += data
                    self._cond.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def _callback(self, outdata, frames, time_info, status) -> None:  # hilo de audio: rápido y sin bloquear
        with self._cond:
            n = min(frames * self._fb, len(self._buf))
            n -= n % self._fb
            chunk = bytes(self._buf[:n])
            del self._buf[:n]
            finished = self._eof and not self._buf
            self._cond.notify_all()
        got = n // self._fb
        if got:
            outdata[:got] = np.frombuffer(chunk, np.float32).reshape(got, -1)
        if got < frames:
            outdata[got:] = 0
            if finished:
                raise self._sd.CallbackStop

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._stream is not None:
            for fn in (self._stream.stop, self._stream.close):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    pass
        try:
            self._proc.kill()
            self._proc.wait(timeout=2)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass


def play_audio(audio, t: float = 0.0, waveform=None, sr: int = SAMPLE_RATE):
    """Hace sonar el audio del proyecto (`AudioConfig`) desde el instante `t` de la línea de tiempo.

    Usa el archivo original en estéreo; sin ffmpeg (o si el archivo ya no está) usa `waveform`, la señal mono
    del análisis. Devuelve el módulo sounddevice. Lanza la excepción de sounddevice si no hay salida de sonido.
    """
    global _current
    from ..utils.tools import find_tool

    sd = load_sounddevice()
    stop(sd)
    t = max(float(t), 0.0)
    remaining = None if audio.duration is None else audio.duration - t
    if remaining is not None and remaining <= 0:
        return sd
    ff = find_tool("ffmpeg")
    if ff and audio.file and Path(audio.file).is_file():
        stream = FileStream(sd, ff, audio.file, offset=audio.start + t, duration=remaining)
        with _current_lock:
            _current = stream
        return sd
    if waveform is None:
        raise RuntimeError("no hay ffmpeg para leer el audio")
    sd.play(waveform[int(t * sr):], sr)
    return sd


def play(waveform, sr: int, start_s: float = 0.0):
    """Reproduce la señal `waveform` (mono) desde `start_s`. Devuelve el módulo sounddevice."""
    sd = load_sounddevice()
    stop(sd)
    sd.play(waveform[int(max(start_s, 0.0) * sr):], sr)
    return sd


def stop(sd: Optional[object] = None) -> None:
    """Detiene lo que suene: la lectura del archivo y cualquier sd.play()."""
    global _current
    with _current_lock:
        stream, _current = _current, None
    if stream is not None:
        stream.close()
    try:
        (sd or load_sounddevice()).stop()
    except Exception:  # noqa: BLE001
        pass
