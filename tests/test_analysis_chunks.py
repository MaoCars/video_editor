"""Análisis por bloques: mismo resultado que con el espectrograma entero, memoria acotada, progreso y cancelación."""
import threading

import numpy as np
import pytest

from musicviz.audio.analysis import AnalysisCancelled, _band_matrix, _spectral_stats, analyze
from musicviz.config import AudioConfig
from tests.conftest import synth_track

SR = 22050


def _reference(signal, n_frames, hop, fft_size, sr, W):
    """Implementación anterior (todas las ventanas y su FFT de una vez), como referencia."""
    half = fft_size // 2
    padded = np.pad(signal, (half, fft_size))
    starts = np.round(np.arange(n_frames) * hop).astype(np.int64)
    frames = padded[starts[:, None] + np.arange(fft_size)[None, :]]
    spec = np.abs(np.fft.rfft(frames * np.hanning(fft_size).astype(np.float32), axis=1)).astype(np.float32) * (2.0 / fft_size)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sr)
    energy = lambda lo, hi: np.sqrt(np.mean(spec[:, (freqs >= lo) & (freqs < hi)] ** 2, axis=1))  # noqa: E731
    log_spec = np.log1p(spec * 200.0)
    low_log = np.log1p(spec[:, freqs < 150.0] * 400.0)
    return {
        "bands_lin": spec @ W.T, "bass_raw": energy(20, 160), "mid_raw": energy(160, 2500), "treble_raw": energy(2500, min(16000, sr / 2)),
        "rms_raw": np.sqrt(np.mean(frames**2, axis=1)),
        "flux": np.sum(np.maximum(np.diff(log_spec, axis=0, prepend=log_spec[:1]), 0), axis=1),
        "kick_flux": np.sum(np.maximum(np.diff(low_log, axis=0, prepend=low_log[:1]), 0), axis=1),
    }


@pytest.mark.parametrize("chunk", [1, 7, 64, 1024, 100000])
def test_chunked_stats_match_full_spectrogram(chunk):
    sig = synth_track(duration=3.0)
    fps, fft = 30.0, 2048
    n_frames = int(np.ceil(len(sig) / SR * fps))
    W, _ = _band_matrix(fft // 2 + 1, SR, fft, 48, 30, 11000)
    want = _reference(sig, n_frames, SR / fps, fft, SR, W)
    got = _spectral_stats(sig, n_frames, SR / fps, fft, SR, W, chunk=chunk)
    for name, ref in want.items():
        np.testing.assert_allclose(getattr(got, name), ref, rtol=1e-5, atol=1e-7, err_msg=name)


def test_analyze_same_result_for_any_block_size():
    cfg = AudioConfig(file="x.wav", bands=32)
    sig = synth_track(duration=4.0)
    a = analyze(cfg, fps=30.0, waveform=sig, sr=SR, chunk=13)
    b = analyze(cfg, fps=30.0, waveform=sig, sr=SR, chunk=100000)
    for name in ("spectrum", "bass", "kick", "beats", "drop", "onset", "energy_integral"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-5, atol=1e-6, err_msg=name)
    assert a.bpm == b.bpm


def test_progress_and_cancel():
    cfg = AudioConfig(file="x.wav", bands=16)
    sig = synth_track(duration=4.0)
    seen = []
    analyze(cfg, fps=30.0, waveform=sig, sr=SR, chunk=10, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0) and len(seen) >= 10
    cancel = threading.Event()

    def stop_halfway(f):
        if f > 0.5:
            cancel.set()

    with pytest.raises(AnalysisCancelled):
        analyze(cfg, fps=30.0, waveform=sig, sr=SR, chunk=10, progress=stop_halfway, cancel=cancel)


def test_memory_does_not_grow_with_duration():
    """El pico de memoria extra del análisis no depende de la duración (antes ~190 MB por minuto)."""
    import tracemalloc

    cfg = AudioConfig(file="x.wav", bands=64)
    peaks = []
    for seconds in (20, 80):
        sig = np.random.default_rng(0).standard_normal(SR * seconds).astype(np.float32) * 0.3
        tracemalloc.start()
        analyze(cfg, fps=60.0, waveform=sig, sr=SR)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak / 1e6 - sig.nbytes / 1e6 * 2)  # descontar la señal y su copia normalizada
    assert peaks[1] < peaks[0] * 2.5 + 20, peaks  # 4 veces más audio: el extra crece como mucho con los resultados por frame


def test_cancel_while_reading_file_and_input_left_untouched(tmp_path):
    import soundfile as sf

    from musicviz.audio.analysis import load_audio

    sig = synth_track(duration=2.0)
    path = tmp_path / "a.wav"
    sf.write(path, sig, SR)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(AnalysisCancelled):
        analyze(AudioConfig(file=str(path)), fps=30.0, cancel=cancel)
    loaded = load_audio(path, sr=SR)
    assert loaded.flags.writeable and abs(len(loaded) - len(sig)) <= 2
    # un array del que llama no se modifica (la normalización en el sitio sólo se hace con la señal propia)
    mine = sig.copy() * 0.5
    before = mine.copy()
    analyze(AudioConfig(file=str(path), bands=16), fps=30.0, waveform=mine, sr=SR)
    np.testing.assert_array_equal(mine, before)
