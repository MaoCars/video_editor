"""Hilo de render de la interfaz: un solo hilo con contexto OpenGL persistente y escena en caché.

- El contexto OpenGL, los shaders compilados y los framebuffers se crean una vez (GpuResources): crear un
  contexto cuesta 20-100 ms en Windows y compilar los shaders otro tanto.
- Si sólo cambia el instante de tiempo, la escena se reutiliza tal cual.
- Si se edita el proyecto, sólo se vuelve a preparar el fondo, capa o efecto que cambió (PreparedCache).
"""
from __future__ import annotations

import queue
import threading
import traceback
from typing import Any, Callable, Optional

from ..audio.analysis import AudioFeatures
from ..config import ProjectConfig
from ..audio.analysis import AnalysisCancelled
from ..render.engine import PreparedCache, SceneBase, analyze_project, make_scene, output_size, resolve_backend


class RenderService:
    def __init__(self, on_error: Optional[Callable[[str], None]] = None):
        self._jobs: "queue.Queue[tuple[Optional[str], Callable[[RenderService], Any]]]" = queue.Queue()
        self._on_error = on_error
        self._scene: Optional[SceneBase] = None
        self._scene_key: Optional[tuple] = None
        self._features: Optional[AudioFeatures] = None
        self._features_key: Optional[str] = None
        self._prepared = PreparedCache()
        self._analysis_cancel = threading.Event()
        self._cancelled_key: Optional[str] = None
        self._gpu = None  # GpuResources, creado en el hilo de render la primera vez que hace falta
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="musicviz-render", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ cola
    def submit(self, fn: Callable[["RenderService"], Any], key: Optional[str] = None) -> None:
        """Encola un trabajo. Si `key` coincide con trabajos pendientes, los sustituye (sólo importa el último)."""
        if key is not None:
            self._drop_pending(key)
        self._jobs.put((key, fn))

    def _drop_pending(self, key: str) -> None:
        kept = []
        try:
            while True:
                item = self._jobs.get_nowait()
                if item[0] != key:
                    kept.append(item)
        except queue.Empty:
            pass
        for item in kept:
            self._jobs.put(item)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                key, fn = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                fn(self)
            except AnalysisCancelled:
                pass  # el usuario lo canceló: quien pidió el análisis ya lo comunicó
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                if self._on_error:
                    self._on_error(str(exc))
        self._release_scene()
        self._prepared.clear()
        if self._gpu is not None:
            self._gpu.release()
            self._gpu = None

    def shutdown(self, wait: float = 0.0) -> None:
        """Pide al hilo de render que termine; con `wait` espera hasta ese número de segundos a que lo haga."""
        self._stop.set()
        if wait > 0 and threading.current_thread() is not self._thread:
            self._thread.join(wait)

    # ------------------------------------------------------------------ recursos (sólo desde el hilo de render)
    def cancel_analysis(self) -> None:
        """Interrumpe el análisis en curso (desde cualquier hilo). Ese audio no se vuelve a analizar solo
        hasta que cambie o se llame a retry_analysis()."""
        self._analysis_cancel.set()

    def retry_analysis(self) -> None:
        """Permite volver a analizar un audio cuyo análisis se canceló (al pulsar Reproducir o Renderizar)."""
        self._cancelled_key = None

    def features_for(
        self, project: ProjectConfig, on_analyzing: Optional[Callable[[], None]] = None,
        on_ready: Optional[Callable[[AudioFeatures], None]] = None, on_progress: Optional[Callable[[float], None]] = None,
    ) -> AudioFeatures:
        key = project.audio.model_dump_json() + f"|{project.output.fps}"
        if self._features is None or key != self._features_key:
            if key == self._cancelled_key:
                raise AnalysisCancelled("Análisis cancelado")
            if on_analyzing:
                on_analyzing()
            self._analysis_cancel.clear()
            try:
                feats = analyze_project(project, progress=on_progress, cancel=self._analysis_cancel)
            except AnalysisCancelled:
                self._cancelled_key = key
                raise
            self._cancelled_key = None
            self._features = feats
            self._features_key = key
            self._release_scene()
            self._prepared.clear()  # lo preparado depende del audio
            if on_ready:
                on_ready(self._features)
        return self._features

    @property
    def features(self) -> Optional[AudioFeatures]:
        return self._features

    def scene_for(self, project: ProjectConfig, scale: float) -> SceneBase:
        w, h = output_size(project, scale)
        key = (project.model_dump_json(), w, h, id(self._features))
        if self._scene is None or key != self._scene_key:
            feats = self.features_for(project)
            self._release_scene()
            backend = resolve_backend(project.output.backend)
            gpu = self._gpu_resources() if backend == "gpu" else None
            self._prepared.begin()
            try:
                self._scene = make_scene(project, feats, w, h, backend, cache=self._prepared, gpu=gpu)
            finally:
                self._prepared.end()  # libera lo que la nueva escena ya no usa
            self._scene_key = key
        return self._scene

    def _gpu_resources(self):
        if self._gpu is None:
            from ..render.gpu.scene import GpuResources

            self._gpu = GpuResources()
        return self._gpu

    @property
    def prepared(self) -> PreparedCache:
        return self._prepared

    def invalidate_scene(self) -> None:
        self._scene_key = None

    def _release_scene(self) -> None:
        if self._scene is not None:
            try:
                self._scene.close()
            except Exception:  # noqa: BLE001
                pass
            self._scene = None
            self._scene_key = None
