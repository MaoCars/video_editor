"""Diálogo «Renderizar por lotes»: varias canciones con el mismo diseño (plantilla o proyecto actual)."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from ..batch import BatchJob, plan_from_project, plan_from_template
from ..config import ProjectConfig
from ..templates import TEMPLATES
from .template_dialog import AUDIO_TYPES, IMAGE_TYPES
from .tooltip import add_tooltip


class BatchDialog(tk.Toplevel):
    """Al pulsar «Renderizar» llama a `on_start(trabajos, escala)` y se cierra."""

    def __init__(self, master, project: ProjectConfig, on_start: Callable[[list[BatchJob], float], None], songs: Optional[list[str]] = None):
        super().__init__(master)
        self.title("Renderizar por lotes")
        self.transient(master)
        self.resizable(False, False)
        self.project = project
        self.on_start = on_start
        self.jobs: Optional[list[BatchJob]] = None

        self.source_var = tk.StringVar(value="template")
        self._names = {tpl.name: key for key, tpl in TEMPLATES.items()}  # «Trap Nation» -> "trap_nation"
        self.template_var = tk.StringVar(value=TEMPLATES["trap_nation"].name)
        self.logo_var = tk.StringVar()
        self.bg_var = tk.StringVar()
        self.colors_var = tk.BooleanVar(value=True)
        self.out_var = tk.StringVar()
        self.scale_var = tk.StringVar(value="1.0")

        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Canciones", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, sticky="nw")
        box = ttk.Frame(f)
        box.grid(row=0, column=1, columnspan=2, sticky="ew")
        self.songs = tk.Listbox(box, height=7, width=58, selectmode="extended")
        self.songs.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(box)
        side.pack(side="left", fill="y", padx=(6, 0))
        ttk.Button(side, text="Añadir…", command=self._add_songs).pack(fill="x")
        ttk.Button(side, text="Quitar", command=self._remove_songs).pack(fill="x", pady=(4, 0))
        for s in songs or []:
            self.songs.insert("end", s)
        ttk.Label(f, text="Un video por canción. Artista y título salen del nombre de cada archivo («Artista - Título.mp3»).",
                  foreground="#777", font=("TkDefaultFont", 8)).grid(row=1, column=1, columnspan=2, sticky="w", pady=(2, 8))

        ttk.Label(f, text="Diseño", font=("TkDefaultFont", 10, "bold")).grid(row=2, column=0, sticky="nw")
        src = ttk.Frame(f)
        src.grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(src, text="Plantilla", value="template", variable=self.source_var, command=self._source_changed).pack(side="left")
        current = ttk.Radiobutton(src, text="El proyecto abierto", value="project", variable=self.source_var, command=self._source_changed)
        current.pack(side="left", padx=(14, 0))
        add_tooltip("Usa capas, efectos y colores del proyecto actual. En los textos, el artista y el título de la canción actual "
                    "(o los marcadores {artista} y {titulo}) se cambian por los de cada canción.", current)

        self.tpl_frame = ttk.Frame(f)
        self.tpl_frame.grid(row=3, column=1, columnspan=2, sticky="ew", pady=(6, 0))
        self.tpl_frame.columnconfigure(1, weight=1)
        ttk.Label(self.tpl_frame, text="Estilo").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.tpl_frame, textvariable=self.template_var, values=list(self._names), state="readonly", width=16).grid(row=0, column=1, sticky="w", pady=2)
        self._file_row(self.tpl_frame, 1, "Logo / portada", self.logo_var, IMAGE_TYPES)
        self._file_row(self.tpl_frame, 2, "Imagen de fondo", self.bg_var, IMAGE_TYPES)
        ttk.Checkbutton(self.tpl_frame, text="Colores a partir del logo", variable=self.colors_var).grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))

        out = ttk.Frame(f)
        out.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        out.columnconfigure(1, weight=1)
        ttk.Label(out, text="Carpeta de salida").grid(row=0, column=0, sticky="w", padx=(0, 10))
        e = ttk.Entry(out, textvariable=self.out_var, width=44)
        e.grid(row=0, column=1, sticky="ew")
        add_tooltip("Vacío = cada video junto a su canción.", e)
        ttk.Button(out, text="Elegir…", command=self._pick_folder).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(out, text="Escala").grid(row=1, column=0, sticky="w", pady=(6, 0))
        sc = ttk.Combobox(out, textvariable=self.scale_var, values=["1.0", "0.75", "0.5"], width=6)
        sc.grid(row=1, column=1, sticky="w", pady=(6, 0))
        add_tooltip("1.0 = la resolución del proyecto (1080p); 0.5 = la mitad, para probar rápido.", sc)

        buttons = ttk.Frame(f)
        buttons.grid(row=5, column=0, columnspan=3, sticky="e", pady=(14, 0))
        ttk.Button(buttons, text="Cancelar", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text="Renderizar", command=self._start, style="Accent.TButton").pack(side="right", padx=(0, 8))
        self.bind("<Escape>", lambda e: self.destroy())
        self._source_changed()

    def _file_row(self, f, row, label, var, types):
        ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        ttk.Entry(f, textvariable=var, width=38).grid(row=row, column=1, sticky="ew", pady=2)

        def pick():
            path = filedialog.askopenfilename(parent=self, filetypes=types)
            if path:
                var.set(path)

        ttk.Button(f, text="Elegir…", command=pick).grid(row=row, column=2, padx=(6, 0))

    def _source_changed(self):
        state = "normal" if self.source_var.get() == "template" else "disabled"
        for child in self.tpl_frame.winfo_children():
            try:
                child.configure(state="readonly" if isinstance(child, ttk.Combobox) and state == "normal" else state)
            except tk.TclError:
                pass

    def _add_songs(self):
        for path in filedialog.askopenfilenames(parent=self, filetypes=AUDIO_TYPES):
            if path not in self.songs.get(0, "end"):
                self.songs.insert("end", path)

    def _remove_songs(self):
        for i in reversed(self.songs.curselection()):
            self.songs.delete(i)

    def _pick_folder(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.out_var.set(path)

    def _start(self):
        songs = list(self.songs.get(0, "end"))
        if not songs:
            messagebox.showwarning("Sin canciones", "Añade al menos una canción.", parent=self)
            return
        missing = [s for s in songs if not Path(s).is_file()]
        if missing:
            messagebox.showwarning("Archivo no encontrado", "No existen:\n" + "\n".join(missing), parent=self)
            return
        try:
            scale = float(self.scale_var.get())
            if not 0.05 <= scale <= 2.0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Escala inválida", "La escala debe ser un número entre 0.05 y 2.", parent=self)
            return
        out_dir = self.out_var.get().strip() or None
        try:
            if self.source_var.get() == "template":
                key = self._names.get(self.template_var.get(), self.template_var.get())
                jobs = plan_from_template(songs, key, logo=self.logo_var.get().strip() or None,
                                          background=self.bg_var.get().strip() or None, match_colors=bool(self.colors_var.get()), out_dir=out_dir)
            else:
                jobs = plan_from_project(songs, self.project, out_dir=out_dir)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("No se pudo preparar el lote", str(exc), parent=self)
            return
        self.jobs = jobs
        self.destroy()
        self.on_start(jobs, scale)
