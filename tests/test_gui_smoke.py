"""Prueba de humo de la interfaz gráfica. Se omite si no hay tkinter o no hay pantalla
(en Linux ejecuta `xvfb-run -a pytest`)."""
import time

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture
def app(audio_cfg, tmp_path, monkeypatch, request):
    monkeypatch.setenv("MUSICVIZ_CONFIG_DIR", str(tmp_path / "cfg"))
    if request.node.get_closest_marker("dnd"):
        monkeypatch.delenv("MUSICVIZ_NO_DND", raising=False)
    from musicviz.gui.app import App
    from musicviz.presets import load_preset

    project = load_preset("trap_nation", audio_cfg.file, str(tmp_path / "out.mp4"))
    project.output.width, project.output.height, project.output.fps = 320, 180, 30
    yaml_path = tmp_path / "proyecto.yaml"
    project.save(yaml_path)
    try:
        application = App(str(yaml_path))
    except tk.TclError as exc:
        pytest.skip(f"sin pantalla disponible: {exc}")
    yield application
    application.dirty = False
    application._stop_play()
    application.renderer.shutdown(wait=15)  # que ningún trabajo de esta prueba siga vivo en la siguiente
    from musicviz.gui.dnd import disable_file_drop

    disable_file_drop(application)
    application.destroy()


def _pump(app, condition, timeout=90.0):
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        app.update()
        time.sleep(0.02)
    return condition()


def test_gui_loads_previews_and_edits(app, tmp_path):
    from musicviz.config import GlitchEffect
    from musicviz.gui.recent import load_recent

    assert app.project.output.path.endswith("out.mp4")  # la ruta de salida no se pierde al cargar
    assert _pump(app, lambda: app._photo is not None), "la vista previa no se generó"
    assert app._features is not None and app._features.n_frames > 0
    assert len(load_recent()) == 1

    # edición de listas
    n_eff = len(app.project.effects)
    app._add_item("effects", GlitchEffect)
    assert len(app.project.effects) == n_eff + 1 and app.project.effects[-1].type == "glitch"
    app._dup_item("effects")
    app._move_item("effects", -1)
    app._del_item("effects")
    assert len(app.project.effects) == n_eff + 1
    assert app.dirty

    # cambio de un campo mediante el formulario → la vista previa se vuelve a pedir
    app.nb.select(1)
    app.layers_list.selection_clear(0, "end")
    app.layers_list.selection_set(1)
    app._show_item_form("layers")
    app._photo = None
    app._set_item("layers", 1, app.project.layers[1].model_copy(update={"radius": 0.3}))
    assert app.project.layers[1].radius == 0.3
    assert _pump(app, lambda: app._photo is not None)

    # editor de colores: quitar y añadir muestras sin pasar por el selector
    from musicviz.gui.app import ColorList

    def find_colorlist(widget):
        if isinstance(widget, ColorList):
            return widget
        for child in widget.winfo_children():
            found = find_colorlist(child)
            if found is not None:
                return found
        return None

    app.update()
    cl = find_colorlist(app.layers_form.inner)
    assert cl is not None and len(cl.get()) >= 1
    if len(cl.get()) < 2:  # las ondas de Trap Nation son de un solo color: añadir otro para probar a quitarlo
        cl._emit(cl.get() + ["#00ff00"])
        assert app.project.layers[1].colors[-1] == "#00ff00"
    n = len(cl.get())
    cl._remove(0)
    assert len(app.project.layers[1].colors) == n - 1
    cl._emit(cl.get() + ["#123456"])
    assert app.project.layers[1].colors[-1] == "#123456"
    cl._reverse()
    assert app.project.layers[1].colors[0] == "#123456"
    cl.var.set("palette")
    cl._from_text()
    assert app.project.layers[1].colors == ["palette"]

    # timeline: saltar, seleccionar, arrastrar bordes y mover
    TI = next(i for i, layer in enumerate(app.project.layers) if layer.type == "text")  # capa de texto del preset
    from types import SimpleNamespace

    tl = app.timeline
    app.update()
    assert tl.project is app.project and tl.features is not None and tl._rows
    x_mid = tl._t2x(tl.duration / 2)
    tl._on_press(SimpleNamespace(x=x_mid, y=5))
    tl._on_release(SimpleNamespace(x=x_mid, y=5))
    assert abs(app.time_var.get() - tl.duration / 2) < 0.1
    row_y = 18 + 46 + 16 + 20 * TI + 10  # fila del texto
    app.project.layers[TI] = app.project.layers[TI].model_copy(update={"start": 1.0, "end": 4.0})
    app._refresh_timeline()
    xa = tl._t2x(4.0)
    tl._on_press(SimpleNamespace(x=xa, y=row_y))  # borde final
    assert tl._drag and tl._drag["what"] == "edge_end" and tl.selected == ("layers", TI)
    tl._on_drag(SimpleNamespace(x=tl._t2x(5.0), y=row_y))
    tl._on_release(SimpleNamespace(x=tl._t2x(5.0), y=row_y))
    assert abs(app.project.layers[TI].end - 5.0) < 0.1
    xm = tl._t2x(3.0)
    tl._on_press(SimpleNamespace(x=xm, y=row_y))  # mover
    tl._on_drag(SimpleNamespace(x=tl._t2x(3.5), y=row_y))
    tl._on_release(SimpleNamespace(x=tl._t2x(3.5), y=row_y))
    assert abs(app.project.layers[TI].start - 1.5) < 0.1 and abs(app.project.layers[TI].end - 5.5) < 0.1
    # keyframes: añadir sin diálogo (directo al modelo), sub-fila en la timeline, mover y borrar
    from musicviz.config import PointKey, ScalarKey

    app._set_keys(TI, "opacity", [ScalarKey(time=1.0, value=1.0), ScalarKey(time=3.0, value=0.2)])
    app.update()
    key_rows = [r for r in tl._rows if r["kind"] == "keys"]
    assert len(key_rows) == 1 and key_rows[0]["prop"] == "opacity"
    ky = 18 + 46 + 16 + 20 * tl._rows.index(key_rows[0]) + 10
    kx = tl._t2x(3.0)
    hit = tl._hit(kx, ky)
    assert hit and hit["what"] == "key" and hit["k"] == 1
    tl._on_press(SimpleNamespace(x=kx, y=ky))
    tl._on_drag(SimpleNamespace(x=tl._t2x(4.0), y=ky))
    tl._on_release(SimpleNamespace(x=tl._t2x(4.0), y=ky))
    assert abs(app.project.layers[TI].opacity_keys[1].time - 4.0) < 0.1
    tl._on_right(SimpleNamespace(x=tl._t2x(4.0), y=ky))
    assert len(app.project.layers[TI].opacity_keys) == 1
    assert app.project.layers[TI].opacity_keys[0].time == 1.0
    tl._on_wheel(SimpleNamespace(x=x_mid, y=row_y, delta=120, num=None))  # zoom
    assert tl.view1 - tl.view0 < tl.duration
    app.timeline_visible.set(False)
    app._toggle_timeline()
    app.timeline_visible.set(True)
    app._toggle_timeline()

    # vista previa interactiva: seleccionar, arrastrar el texto, rueda y flechas
    app.update()
    assert app._disp is not None
    ox, oy, dw, dh = app._disp
    txt = app.project.layers[TI]
    assert txt.position == (0.5, 0.9) and not txt.position_keys
    x, y = ox + 0.5 * dw, oy + 0.9 * dh
    app._pv_press(SimpleNamespace(x=x, y=y, state=0))
    assert app._sel_layer == TI and app._pdrag and app._pdrag["kind"] == "layer"
    app._pv_drag(SimpleNamespace(x=x, y=y - 0.4 * dh))
    app._pv_release(SimpleNamespace(x=x, y=y - 0.4 * dh))
    assert abs(app.project.layers[TI].position[1] - 0.5) < 0.02 and abs(app.project.layers[TI].position[0] - 0.5) < 0.01
    size0 = app.project.layers[TI].size
    app._pv_wheel(SimpleNamespace(delta=120, num=None))
    assert app.project.layers[TI].size > size0
    app._pv_arrow(SimpleNamespace(keysym="Right", state=1))
    assert app.project.layers[TI].position[0] > 0.5
    # con keyframes de posición, arrastrar crea/actualiza el keyframe del instante actual
    app._set_keys(TI, "position", [PointKey(time=0.0, value=(0.5, 0.5))])
    app.time_var.set(2.0)
    app._pv_press(SimpleNamespace(x=ox + 0.5 * dw, y=oy + 0.5 * dh, state=0))
    app._pv_drag(SimpleNamespace(x=ox + 0.8 * dw, y=oy + 0.5 * dh))
    app._pv_release(SimpleNamespace(x=ox + 0.8 * dw, y=oy + 0.5 * dh))
    keys = app.project.layers[TI].position_keys
    assert len(keys) == 2 and abs(keys[1].time - 2.0) < 0.01 and abs(keys[1].value[0] - 0.8) < 0.02
    # clic en zona vacía selecciona el fondo; rueda = zoom del fondo
    app._pv_press(SimpleNamespace(x=ox + 0.03 * dw, y=oy + 0.03 * dh, state=0))
    assert app._sel_bg and app._sel_layer is None
    app._pv_wheel(SimpleNamespace(delta=120, num=None))
    assert app.project.background.zoom > 1.0

    # reproducción durante un instante
    app._start_play()
    _pump(app, lambda: app.time_var.get() > 0.3, timeout=20)
    app._stop_play()
    assert app.time_var.get() > 0.3

    # guardar y volver a cargar
    app.project_path = tmp_path / "guardado.yaml"
    assert app._save()
    assert (tmp_path / "guardado.yaml").exists()
    assert not app.dirty


def test_gui_render_and_cancel(app, tmp_path, monkeypatch):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg no disponible")
    from tkinter import messagebox

    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    statuses = []
    orig = app._set_status
    monkeypatch.setattr(app, "_set_status", lambda t: (statuses.append(t), orig(t)))
    assert _pump(app, lambda: app._features is not None)
    app.r_duration.set("3")
    app.r_scale.set("0.5")
    app._start_render()
    assert app._rendering
    assert _pump(app, lambda: app.progress["value"] >= 10, timeout=60)
    app._cancel_render()
    assert _pump(app, lambda: not app._rendering, timeout=60)
    # la barra de estado la comparten otros trabajos (la vista previa): se mira el historial de mensajes
    assert any("cancelado" in s.lower() for s in statuses), statuses[-5:]
    assert not (tmp_path / "out.mp4").exists()

    # render corto completo
    app.r_duration.set("0.5")
    app.r_start.set("1")
    app._start_render()
    assert _pump(app, lambda: not app._rendering, timeout=120)
    assert (tmp_path / "out.mp4").exists()


def test_gui_opens_gl_player_window(app, monkeypatch):
    """El botón «Ventana GL» lanza el reproductor OpenGL en un proceso aparte y lo cierra al pulsar de nuevo."""
    import os

    pytest.importorskip("glfw")
    from musicviz.render.gpu import gpu_available

    if not gpu_available() or not os.environ.get("DISPLAY"):
        pytest.skip("sin OpenGL o sin pantalla")
    assert _pump(app, lambda: app._features is not None)
    app.time_var.set(0.5)
    app._toggle_player()
    assert _pump(app, lambda: app._player_proc is not None, timeout=60), "el reproductor no arrancó"
    proc = app._player_proc
    assert proc.is_alive() and app.window_btn.cget("text") == "■ Cerrar ventana"
    app._toggle_player()  # cierra la ventana
    assert not proc.is_alive() and app._player_proc is None and app.window_btn.cget("text") == "⧉ Ventana GL"


def test_gui_undo_redo_and_autosave(app, tmp_path, monkeypatch):
    from musicviz.config import GlitchEffect
    from musicviz.gui import autosave

    assert _pump(app, lambda: app._features is not None)
    n = len(app.project.effects)
    app._add_item("effects", GlitchEffect)
    app._dup_item("effects")
    assert len(app.project.effects) == n + 2 and len(app._undo) == 2
    app._undo_cmd()
    assert len(app.project.effects) == n + 1
    app._undo_cmd()
    assert len(app.project.effects) == n and len(app._redo) == 2
    app._undo_cmd()  # nada más que deshacer: no falla
    app._redo_cmd()
    assert len(app.project.effects) == n + 1 and app.project.effects[-1].type == "glitch"
    app._add_item("effects", GlitchEffect)  # un cambio nuevo descarta el "rehacer"
    assert not app._redo and app.edit_menu.entrycget(1, "state") == "disabled"
    # el autoguardado se escribe poco después del cambio y se borra al guardar
    assert _pump(app, lambda: autosave.pending() is not None, timeout=15)
    info = autosave.pending()
    assert info["original"] and info["original"].endswith("proyecto.yaml")
    assert autosave.load().effects[-1].type == "glitch"
    app._save()
    assert autosave.pending() is None


def test_gui_offers_recovery_on_start(audio_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("MUSICVIZ_CONFIG_DIR", str(tmp_path / "cfg"))
    from musicviz.gui import autosave
    from musicviz.gui.app import App
    from musicviz.presets import load_preset

    project = load_preset("minimal", audio_cfg.file, str(tmp_path / "rec.mp4"))
    project.output.width, project.output.height, project.output.fps = 320, 180, 30
    project.name = "recuperado"
    autosave.write(project, tmp_path / "original.yaml")
    asked = []
    monkeypatch.setattr(App, "_ask_recover", lambda self, info: asked.append(info) or True)
    try:
        app = App(None)
    except tk.TclError as exc:
        pytest.skip(f"sin pantalla disponible: {exc}")
    try:
        assert _pump(app, lambda: bool(asked), timeout=10)
        app.update()
        assert app.project.name == "recuperado" and app.dirty
        assert app.project_path == tmp_path / "original.yaml"
        assert not app._undo  # el historial empieza limpio
    finally:
        app.dirty = False
        app._stop_play()
        app.renderer.shutdown(wait=15)
        app.destroy()
    assert autosave.pending() is not None  # sigue ahí hasta que se guarde o se cierre limpiamente


def test_gui_quick_preview_while_scrubbing(app):
    assert _pump(app, lambda: app._photo is not None)
    app.time_var.set(1.0)
    app._on_time_drag()
    assert app._quick_preview and app._settle_after is not None
    assert _pump(app, lambda: not app._quick_preview and app._settle_after is None, timeout=10)


def test_gui_ab_loop_playback(app):
    assert _pump(app, lambda: app._features is not None)
    app.time_var.set(0.5)
    app._set_loop_a()
    app.time_var.set(1.0)
    app._set_loop_b()
    assert app.loop_var.get() and app._loop_range() == (0.5, 1.0)
    assert app.timeline.loop == (0.5, 1.0)
    app.time_var.set(2.5)  # fuera del tramo: la reproducción empieza en A
    app._start_play()
    # esperar al primer frame (en una máquina lenta, preparar la escena tarda) y luego observar 1.6 s
    assert _pump(app, lambda: float(app.time_var.get()) != 2.5, timeout=60), app.status_var.get()
    deadline = time.time() + 1.6
    seen = []
    while time.time() < deadline:
        app.update()
        seen.append(float(app.time_var.get()))
        time.sleep(0.02)
    assert app._playing, app.status_var.get()
    played = [t for t in seen if t != 2.5]
    assert played and min(played) >= 0.5 and max(played) <= 1.05, (min(played), max(played))
    app._stop_play()
    # B antes de A invalida A; desactivar deja el timeline sin bucle
    app.time_var.set(0.2)
    app._set_loop_b()
    assert app._loop_a is None and app._loop_range() == (0.0, 0.2)
    app.loop_var.set(False)
    app._loop_toggled()
    assert app._loop_range() is None and app.timeline.loop is None


def test_eta_text():
    from musicviz.gui.app import _eta_text

    assert _eta_text(2, 100, 1.0, 30) == ""
    txt = _eta_text(50, 100, 10.0, 30)
    assert "quedan 0:10" in txt and "0.17x" in txt


from tests.fake_audio import FakeSD as _FakeSD  # noqa: E402


def test_gui_playback_sends_song_to_audio_output(app, monkeypatch):
    """Al pulsar Reproducir la canción suena desde el instante actual (regresión: el ejecutable no tenía audio)."""
    from musicviz.audio import playback

    fake = _FakeSD()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: fake)
    assert _pump(app, lambda: app._features is not None)
    feats = app._features
    app.time_var.set(1.0)
    app._start_play()
    assert _pump(app, lambda: bool(fake.streams), timeout=20), app.status_var.get()
    assert fake.calls[-1] == ("stream", 44100, 2)  # el archivo original, en estéreo
    from musicviz.audio import playback as pb

    got = fake.streams[-1].pull(owner=pb._current)
    # empieza en el segundo 1 y llega hasta el final de la canción
    assert abs(len(got) - (feats.duration - 1.0) * 44100) <= 1024 + 1
    ref = feats.waveform[int(1.0 * feats.sr):]
    n = min(len(ref), len(got)) - 100
    assert np.corrcoef(got[:n, 0], ref[:n])[0, 1] > 0.99
    app._stop_play()
    assert fake.calls[-1] == ("stop",)
    assert "sin audio" not in app.status_var.get().lower()


def test_gui_playback_reports_missing_audio_device(app, monkeypatch):
    from musicviz.audio import playback

    class NoDevice(_FakeSD):
        def play(self, data, sr):
            raise RuntimeError("Error opening OutputStream: Invalid device")

        def OutputStream(self, *a, **k):  # noqa: N802
            raise RuntimeError("Error opening OutputStream: Invalid device")

    monkeypatch.setattr(playback, "load_sounddevice", lambda: NoDevice())
    assert _pump(app, lambda: app._features is not None)
    app._start_play()
    assert _pump(app, lambda: "sin audio" in app.status_var.get().lower(), timeout=20)
    assert "salida de sonido" in app.status_var.get()
    assert app._playing  # la imagen sigue reproduciéndose
    app._stop_play()


def _find(widget, cls):
    found = []
    for child in widget.winfo_children():
        if isinstance(child, cls):
            found.append(child)
        found.extend(_find(child, cls))
    return found


def test_gui_slider_drag_is_live_and_one_undo_step(app):
    """Arrastrar un deslizador cambia el valor en vivo con vista rápida y deja un único paso de deshacer."""
    from tkinter import ttk

    assert _pump(app, lambda: app._photo is not None)
    app.nb.select(1)
    app.layers_list.selection_clear(0, "end")
    app.layers_list.selection_set(0)
    app._show_item_form("layers")
    app.update()
    scales = _find(app.layers_form.inner, ttk.Scale)
    assert scales, "los campos numéricos con rango deberían tener deslizador"
    opacity_scale = next(s for s in scales if float(s.cget("to")) == 1.0 and float(s.cget("from")) == 0.0)
    undo_before = len(app._undo)
    original = app.project.layers[0].opacity
    form = opacity_scale.master.master
    while not hasattr(form, "_slider_commit"):
        form = form.master
    form.gesture[0]()                                  # ratón pulsado
    for v in (0.8, 0.6, 0.4):
        opacity_scale.set(v)  # como si el usuario lo moviera: ttk.Scale llama a su command
        app.update()
        time.sleep(0.07)
        app.update()
        assert app._quick_preview                      # vista previa rápida mientras se arrastra
    form._slider_release()                             # ratón suelto
    app.update()
    assert app.project.layers[0].opacity == pytest.approx(0.4)
    assert len(app._undo) == undo_before + 1           # un solo paso de deshacer para todo el arrastre
    app._undo_cmd()
    assert app.project.layers[0].opacity == pytest.approx(original)


def test_gui_keyboard_shortcuts(app, monkeypatch):
    from tkinter import ttk

    assert _pump(app, lambda: app._features is not None)
    calls = []
    monkeypatch.setattr(app, "_toggle_play", lambda: calls.append("play"))
    monkeypatch.setattr(app, "_start_render", lambda: calls.append("render"))
    # Espacio con el foco en la vista previa reproduce; con el foco en una casilla de texto, no
    app.preview.focus_force()
    app.update()
    app.preview.event_generate("<space>")
    app.update()
    entry = _find(app.tab_project.inner, ttk.Entry)[0]
    entry.focus_force()
    app.update()
    entry.event_generate("<space>")
    app.update()
    assert calls == ["play"]
    # Ctrl+R renderiza incluso desde una casilla de texto
    entry.event_generate("<Control-r>")
    app.update()
    assert calls == ["play", "render"]
    # Ctrl+D duplica la capa seleccionada
    app.nb.select(1)
    app.layers_list.selection_clear(0, "end")
    app.layers_list.selection_set(0)
    n = len(app.project.layers)
    app.layers_list.focus_force()
    app.update()
    app.layers_list.event_generate("<Control-d>")
    app.update()
    assert len(app.project.layers) == n + 1
    # F1 abre la lista de atajos
    win = app._show_shortcuts()
    app.update()
    assert win.winfo_exists()
    win.destroy()


def test_gui_form_rows_have_tooltips(app):
    from musicviz.gui.tooltip import Tooltip

    created = []
    orig = Tooltip.__init__

    def spy(self, widget, text):
        created.append(text)
        orig(self, widget, text)

    import musicviz.gui.tooltip as tt

    tt.Tooltip.__init__ = spy
    try:
        app._build_project_tab()
        app.update()
    finally:
        tt.Tooltip.__init__ = orig
    assert len(created) > 30 and all(created)


def test_gui_shows_update_notice(app, monkeypatch):
    import webbrowser

    from musicviz import update

    monkeypatch.delenv("MUSICVIZ_NO_UPDATE_CHECK", raising=False)
    info = {"version": "9.9.9", "url": "https://example.invalid/releases/v9.9.9", "name": "musicviz 9.9.9"}
    monkeypatch.setattr(update, "check_for_update", lambda force=False: (info, True))
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    assert not app.update_btn.winfo_ismapped()
    app._check_updates()
    assert _pump(app, lambda: app.update_btn.winfo_ismapped(), timeout=10)
    assert "9.9.9" in app.update_btn.cget("text")
    app.update_btn.invoke()
    assert opened == [info["url"]]


def test_gui_new_from_template_dialog(app, tmp_path, monkeypatch):
    import shutil

    from PIL import Image

    song = tmp_path / "Artista X - Tema Y.wav"
    shutil.copy(app.project.audio.file, song)
    logo = tmp_path / "logo.png"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(logo)
    app.dirty = False
    dlg = app._new_from_template()
    app.update()
    dlg.audio_var.set(str(song))
    dlg._audio_changed()
    assert dlg.artist_var.get() == "Artista X" and dlg.title_var.get() == "Tema Y"
    dlg.style_var.set("monstercat")
    dlg._style_changed()
    assert dlg.logo_label.cget("text") == "Portada"
    dlg.logo_var.set(str(logo))
    dlg._create()
    app.update()
    assert app.project.name == "Artista X - Tema Y"
    assert any(layer.type == "image" and layer.file == str(logo) for layer in app.project.layers)
    assert app.dirty and app.project_path is None and not app._undo
    assert app.output_var.get().endswith("Tema Y_monstercat.mp4")


@pytest.mark.dnd
def test_gui_drag_and_drop(app, tmp_path, monkeypatch):
    import shutil

    from PIL import Image

    from musicviz.gui.batch_dialog import BatchDialog

    assert app._dnd, "tkdnd debería estar disponible (tkinterdnd2)"
    song = tmp_path / "Otro - Tema.wav"
    shutil.copy(app.project.audio.file, song)
    app._on_drop([str(song)])
    assert app.audio_var.get() == str(song) and app.project.audio.file == str(song)
    if shutil.which("ffmpeg"):
        import subprocess

        clip = tmp_path / "fondo.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=blue:s=64x36:r=30:d=1", "-pix_fmt", "yuv420p", str(clip)], check=True)
        app._on_drop([str(clip)])
        assert app.project.background.type == "video" and app.project.background.video == str(clip)
    img = tmp_path / "logo.png"
    Image.new("RGB", (32, 32), (10, 200, 10)).save(img)
    menu = app._image_use_menu(str(img), 0, 0)  # el menú emergente real espera un clic (en Windows bloquea)
    assert menu.index("end") == 1  # «fondo» y «añadir como imagen»
    menu.invoke(1)
    assert app.project.layers[-1].type == "image" and app.project.layers[-1].file == str(img)
    menu.invoke(0)
    assert app.project.background.type == "image" and app.project.background.image == str(img)
    # varias canciones abren el render por lotes con ellas
    second = tmp_path / "Más - Música.wav"
    shutil.copy(app.project.audio.file, second)
    app._on_drop([str(song), str(second)])
    app.update()
    dialogs = [w for w in app.winfo_children() if isinstance(w, BatchDialog)]
    assert dialogs and list(dialogs[-1].songs.get(0, "end")) == [str(song), str(second)]
    dialogs[-1].destroy()
    # un proyecto .yaml se abre
    proj = tmp_path / "otro.yaml"
    app.project.save(proj)
    app.dirty = False
    app._on_drop([str(proj)])
    assert app.project_path == proj


def test_gui_batch_render(app, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    from tkinter import messagebox

    from musicviz.batch import plan_from_template

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg no disponible")
    dialogs = []
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: dialogs.append(a) or False)
    monkeypatch.setattr(messagebox, "showwarning", lambda *a, **k: dialogs.append(a))
    songs = []
    for name in ("A - Uno.wav", "B - Dos.wav"):
        shutil.copy(app.project.audio.file, tmp_path / name)
        songs.append(str(tmp_path / name))
    jobs = plan_from_template(songs, "monstercat", out_dir=str(tmp_path / "lote"))
    for j in jobs:
        j.project.output.fps, j.project.audio.duration = 15, 1.0
    statuses = []
    orig = app._set_status
    monkeypatch.setattr(app, "_set_status", lambda t: (statuses.append(t), orig(t)))
    app._start_batch(jobs, 0.1)
    assert app._rendering
    assert _pump(app, lambda: not app._rendering, timeout=180)
    assert all(Path(j.output).is_file() for j in jobs)
    # la barra de estado la comparten otros trabajos (la vista previa): se comprueban los mensajes del lote
    # (si falla, el mensaje incluye el resumen del lote con el error de cada canción)
    assert any(s.startswith("Video 2/2") for s in statuses) and any("2 videos listos" in s for s in statuses), (statuses[-6:], dialogs)


def test_gui_remembers_window_size(audio_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("MUSICVIZ_CONFIG_DIR", str(tmp_path / "cfg"))
    from musicviz.gui.app import App
    from musicviz.gui.settings import load_settings, save_settings
    from musicviz.presets import load_preset

    project = load_preset("minimal", audio_cfg.file, str(tmp_path / "o.mp4"))
    path = tmp_path / "p.yaml"
    project.save(path)
    save_settings(welcome_done=True)
    try:
        app = App(str(path))
    except tk.TclError as exc:
        pytest.skip(f"sin pantalla disponible: {exc}")
    app.geometry("1150x760+20+30")
    app.update()
    # el sistema puede ajustar el tamaño a la pantalla (en CI de Windows es pequeña): vale el que tenga de verdad
    w, h = app.winfo_width(), app.winfo_height()
    app._save_window()
    app.dirty = False
    app.renderer.shutdown(wait=15)
    app.destroy()
    assert load_settings()["window_geometry"].startswith(f"{w}x{h}")
    app2 = App(str(path))
    try:
        app2.update()
        # nunca más grande que la pantalla, ni más pequeña que el mínimo de la ventana
        min_w, min_h = app2.minsize()
        sw, sh = app2.winfo_screenwidth(), app2.winfo_screenheight()
        want_w, want_h = max(min(w, sw), min_w), max(min(h, sh), min_h)
        assert abs(app2.winfo_width() - want_w) <= 2 and abs(app2.winfo_height() - want_h) <= 2
    finally:
        app2.dirty = False
        app2.renderer.shutdown(wait=15)
        app2.destroy()


def test_gui_stop_before_scene_ready_never_starts_audio(app, monkeypatch):
    """Regresión: detener la reproducción mientras se prepara la escena no debe arrancar el sonido después."""
    from musicviz.audio import playback

    fake = _FakeSD()
    monkeypatch.setattr(playback, "load_sounddevice", lambda: fake)
    assert _pump(app, lambda: app._features is not None)
    svc = app.renderer
    original = svc.scene_for
    entered = []

    def slow_scene_for(project, scale):
        entered.append(1)
        time.sleep(0.6)  # como una escena pesada en una máquina lenta
        return original(project, scale)

    monkeypatch.setattr(svc, "scene_for", slow_scene_for)
    app._start_play()
    assert _pump(app, lambda: bool(entered), timeout=20)
    app._stop_play()  # el usuario detiene antes de que la escena esté lista
    deadline = time.time() + 2.0
    while time.time() < deadline:
        app.update()
        time.sleep(0.02)
    assert not any(c[0] in ("play", "stream") for c in fake.calls), fake.calls


def test_gui_analysis_progress_and_cancel(app, tmp_path, monkeypatch):
    """El análisis muestra el porcentaje; ✖ Cancelar lo detiene y ese audio no se reanaliza solo hasta pulsar Reproducir."""
    import shutil

    from musicviz.audio.analysis import AnalysisCancelled
    from musicviz.gui import renderer as renderer_mod

    assert _pump(app, lambda: app._features is not None)
    real = renderer_mod.analyze_project
    calls = []

    def slow_analyze(project, use_cache=True, *, progress=None, cancel=None):
        calls.append(1)
        for i in range(200):  # como una mezcla larga: avanza despacio y mira si se canceló
            if cancel is not None and cancel.is_set():
                raise AnalysisCancelled("Análisis cancelado")
            if progress:
                progress(i / 200)
            time.sleep(0.01)
        return real(project, use_cache=use_cache)

    monkeypatch.setattr(renderer_mod, "analyze_project", slow_analyze)
    statuses = []
    orig = app._set_status
    monkeypatch.setattr(app, "_set_status", lambda t: (statuses.append(t), orig(t)))
    other = tmp_path / "otra.wav"
    shutil.copy(app.project.audio.file, other)
    app.project.audio = app.project.audio.model_copy(update={"file": str(other)})
    app._request_preview(force=True)
    assert _pump(app, lambda: app._analyzing and any("%" in s for s in statuses), timeout=30), statuses[-3:]
    assert str(app.cancel_btn["state"]) == "normal" and app.progress["value"] > 0
    app._cancel_render()
    assert _pump(app, lambda: any("Análisis cancelado" in s for s in statuses), timeout=30), statuses[-3:]
    assert not app._analyzing and str(app.cancel_btn["state"]) == "disabled" and app.progress["value"] == 0
    # editar no vuelve a lanzar el análisis cancelado
    n = len(calls)
    app._request_preview(force=True)
    for _ in range(20):
        app.update()
        time.sleep(0.02)
    assert len(calls) == n
    # Reproducir sí: analiza de nuevo y llegan las características
    app._start_play()
    assert _pump(app, lambda: len(calls) == n + 1 and not app._analyzing and app.renderer.features is not None
                 and app.renderer.features.duration > 0, timeout=60), statuses[-3:]
    app._stop_play()
