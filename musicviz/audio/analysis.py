"""Análisis de audio: carga, espectro por frame, bandas, energía, beats, kicks y drops."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..config import AudioConfig
from ..utils.mathx import attack_release, decay_envelope, moving_average, normalize_percentile

DEFAULT_SR = 44100
CHUNK_FRAMES = 1024  # frames de video por bloque al analizar: la memoria no crece con la duración de la canción


class AnalysisCancelled(Exception):
    """El usuario canceló el análisis del audio."""


# --------------------------------------------------------------------------- carga


def _ffmpeg_path() -> Optional[str]:
    from ..render.exporter import find_tool

    return find_tool("ffmpeg")


def load_audio(path: str | Path, sr: int = DEFAULT_SR, start: float = 0.0, duration: Optional[float] = None, cancel=None) -> np.ndarray:
    """Carga cualquier formato soportado por ffmpeg como mono float32 en [-1, 1].

    Si ffmpeg no está disponible usa soundfile (wav/flac/ogg/mp3 según libsndfile).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de audio: {path}")
    ff = _ffmpeg_path()
    if ff:
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", str(path)]
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
        # Se lee a un bytearray (escribible) para que analyze() normalice en el sitio: una sola copia de la señal
        # en memoria, aunque sea una mezcla de una hora (~635 MB a 44,1 kHz).
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        buf = bytearray()
        assert proc.stdout is not None and proc.stderr is not None
        while True:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait()
                raise AnalysisCancelled("Análisis cancelado")
            chunk = proc.stdout.read(1 << 20)
            if not chunk:
                break
            buf += chunk
        err = proc.stderr.read()
        proc.wait()
        if proc.returncode != 0 or len(buf) < 4:
            raise RuntimeError(f"ffmpeg no pudo decodificar {path.name}: {err.decode(errors='ignore').strip()}")
        del buf[len(buf) - len(buf) % 4:]
        return np.frombuffer(buf, dtype=np.float32)

    import soundfile as sf  # fallback

    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if file_sr != sr:
        # Remuestreo lineal (sólo en el camino de respaldo sin ffmpeg; suficiente para el análisis)
        n_out = int(round(len(mono) * sr / file_sr))
        mono = np.interp(np.linspace(0.0, len(mono) - 1, n_out), np.arange(len(mono)), mono).astype(np.float32)
    s0 = int(start * sr)
    s1 = len(mono) if duration is None else min(len(mono), s0 + int(duration * sr))
    return np.ascontiguousarray(mono[s0:s1], dtype=np.float32)


# --------------------------------------------------------------------------- estructuras


@dataclass
class FrameFeatures:
    """Características de audio de un frame concreto (todo normalizado a [0, 1])."""

    index: int
    time: float
    spectrum: np.ndarray
    bass: float
    mid: float
    treble: float
    rms: float
    onset: float
    is_beat: bool
    beat_env: float
    kick: float
    drop: float
    progress: float
    # Estado de la sección activa (lo rellena el motor de render antes de dibujar)
    palette: Optional[np.ndarray] = None  # (n, 4) RGBA float
    intensity: float = 1.0
    section: str = ""

    def drive(self, trigger: str, threshold: float = 0.5) -> float:
        """Valor 0..1 que controla un efecto según el tipo de disparador."""
        if trigger == "always":
            return 1.0
        if trigger == "beat":
            return self.beat_env
        if trigger == "kick":
            return self.kick
        if trigger == "drop":
            return self.drop
        value = {"bass": self.bass, "energy": self.rms, "treble": self.treble}.get(trigger, 0.0)
        if threshold >= 1.0:
            return 0.0
        return float(np.clip((value - threshold) / (1.0 - threshold), 0.0, 1.0))


@dataclass
class AudioFeatures:
    sr: int
    fps: float
    n_frames: int
    duration: float
    bpm: float
    band_freqs: np.ndarray
    spectrum: np.ndarray  # (n_frames, n_bands)
    bass: np.ndarray
    mid: np.ndarray
    treble: np.ndarray
    rms: np.ndarray
    onset: np.ndarray
    beats: np.ndarray  # bool
    beat_env: np.ndarray
    kick: np.ndarray
    kick_onsets: np.ndarray  # bool
    drop: np.ndarray
    energy_integral: np.ndarray  # ∫ rms dt (segundos "musicales")
    waveform: np.ndarray = field(repr=False)  # mono float32

    @property
    def samples_per_frame(self) -> float:
        return self.sr / self.fps

    @property
    def beat_times(self) -> np.ndarray:
        return np.nonzero(self.beats)[0] / self.fps

    @property
    def kick_times(self) -> np.ndarray:
        return np.nonzero(self.kick_onsets)[0] / self.fps

    def frame(self, i: int) -> FrameFeatures:
        i = int(np.clip(i, 0, self.n_frames - 1))
        return FrameFeatures(
            index=i,
            time=i / self.fps,
            spectrum=self.spectrum[i],
            bass=float(self.bass[i]),
            mid=float(self.mid[i]),
            treble=float(self.treble[i]),
            rms=float(self.rms[i]),
            onset=float(self.onset[i]),
            is_beat=bool(self.beats[i]),
            beat_env=float(self.beat_env[i]),
            kick=float(self.kick[i]),
            drop=float(self.drop[i]),
            progress=i / max(self.n_frames - 1, 1),
        )

    def waveform_window(self, t: float, n_samples: int) -> np.ndarray:
        """Ventana de `n_samples` muestras centrada en el tiempo t (rellena con ceros en bordes)."""
        center = int(round(t * self.sr))
        start = center - n_samples // 2
        out = np.zeros(n_samples, np.float32)
        s0 = max(start, 0)
        s1 = min(start + n_samples, len(self.waveform))
        if s1 > s0:
            out[s0 - start : s1 - start] = self.waveform[s0:s1]
        return out


# --------------------------------------------------------------------------- análisis


def _band_matrix(n_bins: int, sr: int, fft_size: int, n_bands: int, fmin: float, fmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Matriz (n_bands, n_bins) que agrupa bins FFT en bandas log-espaciadas."""
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sr)
    fmax = min(fmax, sr / 2.0)
    fmin = max(fmin, freqs[1])
    edges = np.geomspace(fmin, fmax, n_bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    W = np.zeros((n_bands, n_bins), np.float32)
    for k in range(n_bands):
        lo, hi = edges[k], edges[k + 1]
        idx = np.nonzero((freqs >= lo) & (freqs < hi))[0]
        if len(idx) == 0:
            # Banda más estrecha que un bin: interpolación lineal entre los dos bins vecinos.
            j = int(np.searchsorted(freqs, centers[k]))
            j = int(np.clip(j, 1, n_bins - 1))
            f = (centers[k] - freqs[j - 1]) / max(freqs[j] - freqs[j - 1], 1e-9)
            W[k, j - 1] = 1.0 - f
            W[k, j] = f
        else:
            W[k, idx] = 1.0 / len(idx)
    return W, centers.astype(np.float32)


@dataclass
class _SpectralStats:
    """Lo que el análisis necesita del espectro, reducido frame a frame (sin guardar el espectrograma entero)."""

    bands_lin: np.ndarray  # (n_frames, n_bands)
    bass_raw: np.ndarray
    mid_raw: np.ndarray
    treble_raw: np.ndarray
    rms_raw: np.ndarray
    flux: np.ndarray
    kick_flux: np.ndarray


def _spectral_stats(
    signal: np.ndarray, n_frames: int, hop: float, fft_size: int, sr: int, W: np.ndarray,
    chunk: int = CHUNK_FRAMES, progress: Optional[Callable[[float], None]] = None,
    cancel=None,
) -> _SpectralStats:
    """STFT por bloques de `chunk` frames. Cada ventana va centrada en i*hop con ceros fuera de la señal.

    Antes se construía la matriz de todas las ventanas y su FFT de una vez: ~190 MB de RAM por minuto de audio
    (una mezcla de 1 h no cabía en 8 GB). Por bloques el pico es de unas decenas de MB y el resultado es idéntico.
    """
    n = len(signal)
    half = fft_size // 2
    window = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sr)

    def mask(lo: float, hi: float) -> np.ndarray:
        return (freqs >= lo) & (freqs < hi)

    m_bass, m_mid, m_treble = mask(20.0, 160.0), mask(160.0, 2500.0), mask(2500.0, min(16000.0, sr / 2))
    m_low = freqs < 150.0
    out = _SpectralStats(
        bands_lin=np.empty((n_frames, W.shape[0]), np.float32),
        bass_raw=np.zeros(n_frames, np.float32), mid_raw=np.zeros(n_frames, np.float32), treble_raw=np.zeros(n_frames, np.float32),
        rms_raw=np.empty(n_frames, np.float32), flux=np.empty(n_frames, np.float32), kick_flux=np.empty(n_frames, np.float32),
    )
    prev_log: Optional[np.ndarray] = None
    prev_low: Optional[np.ndarray] = None
    offsets = np.arange(fft_size)[None, :]
    for c0 in range(0, n_frames, max(int(chunk), 1)):
        if cancel is not None and cancel.is_set():
            raise AnalysisCancelled("Análisis cancelado")
        c1 = min(c0 + max(int(chunk), 1), n_frames)
        starts = np.round(np.arange(c0, c1) * hop).astype(np.int64) - half  # en muestras de la señal original
        lo, hi = max(int(starts[0]), 0), min(int(starts[-1]) + fft_size, n)
        seg = signal[lo:max(hi, lo)]
        span = int(starts[-1]) + fft_size - int(starts[0])  # muestras que cubren las ventanas del bloque
        pad_l = lo - int(starts[0])  # ceros antes del principio de la señal
        segp = np.pad(seg, (pad_l, max(span - pad_l - len(seg), 0)))  # y después del final
        frames = segp[(starts - starts[0])[:, None] + offsets]
        spec = np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32)
        spec *= 2.0 / fft_size
        sl = slice(c0, c1)
        out.bands_lin[sl] = spec @ W.T
        for m, dest in ((m_bass, out.bass_raw), (m_mid, out.mid_raw), (m_treble, out.treble_raw)):
            if np.any(m):
                dest[sl] = np.sqrt(np.mean(spec[:, m] ** 2, axis=1))
        out.rms_raw[sl] = np.sqrt(np.mean(frames**2, axis=1))
        log_spec = np.log1p(spec * 200.0)
        out.flux[sl] = np.sum(np.maximum(np.diff(log_spec, axis=0, prepend=log_spec[:1] if prev_log is None else prev_log), 0.0), axis=1)
        low_log = np.log1p(spec[:, m_low] * 400.0)
        out.kick_flux[sl] = np.sum(np.maximum(np.diff(low_log, axis=0, prepend=low_log[:1] if prev_low is None else prev_low), 0.0), axis=1)
        prev_log, prev_low = log_spec[-1:], low_log[-1:]
        if progress is not None:
            progress(c1 / n_frames)
    return out


def gaussian_smooth_axis1(x: np.ndarray, sigma: float) -> np.ndarray:
    """Suavizado gaussiano a lo largo del eje 1 con bordes replicados (equivale a scipy gaussian_filter1d mode='nearest')."""
    radius = max(int(np.ceil(sigma * 4.0)), 1)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    padded = np.pad(x, ((0, 0), (radius, radius)), mode="edge")
    out = np.empty_like(x, dtype=np.float32)
    out[:] = 0.0
    n = x.shape[1]
    for i, w in enumerate(k):
        out += w * padded[:, i : i + n]
    return out


def _pick_peaks(strength: np.ndarray, fps: float, sensitivity: float, min_interval: float) -> np.ndarray:
    """Detección de picos: máximo local por encima de la media móvil + umbral adaptativo."""
    n = len(strength)
    beats = np.zeros(n, bool)
    if n < 3:
        return beats
    win = max(int(fps * 0.6), 3)
    local_mean = moving_average(strength, win)
    local_std = np.sqrt(np.maximum(moving_average(strength**2, win) - local_mean**2, 0.0))
    thresh = local_mean + (0.35 / max(sensitivity, 1e-3)) * (local_std + 0.08)
    min_gap = max(int(round(min_interval * fps)), 1)
    last = -min_gap
    for i in range(1, n - 1):
        s = strength[i]
        if s >= strength[i - 1] and s > strength[i + 1] and s > thresh[i] and i - last >= min_gap:
            beats[i] = True
            last = i
    return beats


def estimate_bpm(onset: np.ndarray, fps: float, bpm_min: float = 60.0, bpm_max: float = 200.0) -> float:
    """Tempo por autocorrelación de la envolvente de onsets."""
    x = onset - onset.mean()
    if len(x) < int(fps * 2) or not np.any(x):
        return 0.0
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= max(ac[0], 1e-9)
    lag_min = int(fps * 60.0 / bpm_max)
    lag_max = min(int(fps * 60.0 / bpm_min), n - 1)
    if lag_max <= lag_min:
        return 0.0
    seg = ac[lag_min:lag_max]
    # Preferencia suave por tempos cercanos a 120-150 BPM (típico en EDM) para evitar octavas erróneas.
    lags = np.arange(lag_min, lag_max)
    bpms = 60.0 * fps / lags
    weight = np.exp(-0.5 * ((np.log2(bpms / 135.0)) / 0.9) ** 2)
    best = int(np.argmax(seg * weight))
    return float(60.0 * fps / lags[best])


def analyze(
    cfg: AudioConfig, fps: float, waveform: Optional[np.ndarray] = None, sr: int = DEFAULT_SR, *,
    progress: Optional[Callable[[float], None]] = None, cancel=None, chunk: int = CHUNK_FRAMES,
) -> AudioFeatures:
    """Analiza el audio del proyecto y devuelve características por frame de video.

    `progress(fracción)` se llama durante el análisis (0..1) y `cancel` (threading.Event) lo interrumpe con
    AnalysisCancelled. La memoria usada no crece con la duración más allá de la propia señal.
    """
    own = waveform is None  # la señal la cargamos aquí: se puede normalizar en el sitio, sin otra copia
    if waveform is None:
        if progress is not None:
            progress(0.0)
        waveform = load_audio(cfg.file, sr=sr, start=cfg.start, duration=cfg.duration, cancel=cancel)
    if cancel is not None and cancel.is_set():
        raise AnalysisCancelled("Análisis cancelado")
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
        own = True
    if not (own and waveform.flags.writeable):
        waveform = np.array(waveform, dtype=np.float32)  # no tocar el array de quien llama
    peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
    if peak > 0:
        waveform *= np.float32(1.0 / peak)  # normaliza el pico a 1

    duration = len(waveform) / sr
    n_frames = max(int(np.ceil(duration * fps)), 1)
    hop = sr / fps
    fft_size = int(cfg.fft_size)
    n_bins = fft_size // 2 + 1

    # ---- bandas log-espaciadas (la STFT se hace por bloques)
    W, centers = _band_matrix(n_bins, sr, fft_size, cfg.bands, cfg.fmin, cfg.fmax)
    stats = _spectral_stats(waveform, n_frames, hop, fft_size, sr, W, chunk=chunk, progress=progress, cancel=cancel)
    bands_lin = stats.bands_lin
    bands_db = 20.0 * np.log10(bands_lin + 1e-6)
    if cfg.normalize == "per_band":
        bands_norm = normalize_percentile(bands_db, 5.0, 99.5, axis=0)
    else:
        ceil_global = float(np.percentile(bands_db, 99.5))
        if cfg.normalize == "hybrid":
            band_ceil = np.percentile(bands_db, 99.0, axis=0)
            bands_db = bands_db + np.maximum(ceil_global - band_ceil, 0.0) * cfg.tilt
        floor = ceil_global - cfg.dynamic_range
        bands_norm = np.clip((bands_db - floor) / max(ceil_global - floor, 1e-6), 0.0, 1.0).astype(np.float32)
    bands_norm = np.clip(bands_norm * cfg.gain, 0.0, 1.0) ** float(cfg.gamma)
    if cfg.spatial_smoothing > 0 and cfg.bands > 2:
        bands_norm = gaussian_smooth_axis1(bands_norm, cfg.spatial_smoothing)
    spectrum = attack_release(bands_norm, cfg.smoothing.attack, cfg.smoothing.release)

    # ---- energía por rangos
    bass_raw, mid_raw, treble_raw = stats.bass_raw, stats.mid_raw, stats.treble_raw
    bass = attack_release(normalize_percentile(bass_raw, 1.0, 99.0), 0.8, cfg.smoothing.release)
    mid = attack_release(normalize_percentile(mid_raw, 1.0, 99.0), 0.8, cfg.smoothing.release)
    treble = attack_release(normalize_percentile(treble_raw, 1.0, 99.0), 0.8, cfg.smoothing.release)

    rms_raw = stats.rms_raw
    rms = attack_release(normalize_percentile(rms_raw, 1.0, 99.5), 0.8, cfg.smoothing.release)

    # ---- onsets (flujo espectral) y beats
    flux = stats.flux
    onset = normalize_percentile(moving_average(flux, max(int(fps / 30), 1)), 5.0, 99.5)
    beats = _pick_peaks(onset, fps, cfg.beat_sensitivity, cfg.min_beat_interval)
    beat_env = decay_envelope(beats.astype(np.float32), fps, 0.18)

    # ---- kick: onsets sólo en graves (ideal para "golpes" de bass en dubstep/dnb)
    kick_flux = stats.kick_flux
    kick_strength = normalize_percentile(moving_average(kick_flux, max(int(fps / 30), 1)), 5.0, 99.5)
    kick_onsets = _pick_peaks(kick_strength, fps, cfg.beat_sensitivity, cfg.min_beat_interval)
    kick_amp = np.where(kick_onsets, np.clip(bass_raw / max(np.percentile(bass_raw, 99.0), 1e-6), 0.3, 1.0), 0.0)
    kick = decay_envelope(kick_amp.astype(np.float32), fps, 0.22)

    # ---- drop: energía a corto plazo muy por encima de la media a largo plazo
    short = moving_average(rms_raw, max(int(fps * 0.5), 1))
    long_ = moving_average(rms_raw, max(int(fps * 6.0), 1))
    drop = np.clip((short - long_) / max(np.percentile(rms_raw, 99.0), 1e-6) * 2.5, 0.0, 1.0).astype(np.float32)
    drop = attack_release(drop, 0.6, 0.05)

    energy_integral = np.cumsum(rms) / fps

    bpm = estimate_bpm(onset, fps)

    return AudioFeatures(
        sr=sr,
        fps=fps,
        n_frames=n_frames,
        duration=duration,
        bpm=bpm,
        band_freqs=centers,
        spectrum=spectrum.astype(np.float32),
        bass=bass,
        mid=mid,
        treble=treble,
        rms=rms,
        onset=onset,
        beats=beats,
        beat_env=beat_env,
        kick=kick,
        kick_onsets=kick_onsets,
        drop=drop,
        energy_integral=energy_integral.astype(np.float32),
        waveform=waveform,
    )
