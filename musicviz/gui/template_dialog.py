"""Diálogo «Nuevo desde plantilla»: elegir estilo, audio, logo o portada, fondo y nombres, y crear el proyecto."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from ..config import ProjectConfig
from ..templates import TEMPLATES, guess_artist_title, make_from_template
from .tooltip import Tooltip, add_tooltip

AUDIO_TYPES = [("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus *.wma"), ("Todos", "*.*")]
IMAGE_TYPES = [("Imágenes", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Todos", "*.*")]


class TemplateDialog(tk.Toplevel):
    """Al pulsar «Crear» llama a `on_create(proyecto)` y se cierra."""

    def __init__(self, master, on_create: Callable[[ProjectConfig], None], audio: str = "", output: str = ""):
        super().__init__(master)
        self.title("Nuevo desde plantilla")
        self.transient(master)
        self.resizable(False, False)
        self.on_create = on_create
        self.output = output
        self.result: Optional[ProjectConfig] = None
        self._auto_names = ("", "")  # artista/título rellenados a partir del audio (se actualizan si no se tocaron)

        self.style_var = tk.StringVar(value="trap_nation")
        self.audio_var = tk.StringVar(value=audio)
        self.logo_var = tk.StringVar()
        self.bg_var = tk.StringVar()
        self.artist_var = tk.StringVar()
        self.title_var = tk.StringVar()
        self.colors_var = tk.BooleanVar(value=True)

        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Estilo", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, sticky="nw", pady=(0, 6))
        styles = ttk.Frame(f)
        styles.grid(row=0, column=1, columnspan=2, sticky="w", pady=(0, 6))
        for key, tpl in TEMPLATES.items():
            ttk.Radiobutton(styles, text=tpl.name, value=key, variable=self.style_var, command=self._style_changed).pack(side="left", padx=(0, 12))
        self.desc = ttk.Label(f, wraplength=460, foreground="#555", justify="left")
        self.desc.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 10))

        self._file_row(f, 2, "Canción *", self.audio_var, AUDIO_TYPES, "El audio del video (mp3, wav, flac...).", on_pick=self._audio_changed)
        self.logo_label = self._file_row(f, 3, "Logo", self.logo_var, IMAGE_TYPES, "Opcional. Se coloca y recorta según el estilo.")
        self._file_row(f, 4, "Imagen de fondo", self.bg_var, IMAGE_TYPES, "Opcional. Se difumina, oscurece y late con la música. Vacío = fondo de color del estilo.")

        ttk.Label(f, text="Artista").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Entry(f, textvariable=self.artist_var, width=44).grid(row=5, column=1, columnspan=2, sticky="ew", pady=2)
        ttk.Label(f, text="Título").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Entry(f, textvariable=self.title_var, width=44).grid(row=6, column=1, columnspan=2, sticky="ew", pady=2)
        hint = ttk.Label(f, text="Se rellenan solos si el archivo se llama «Artista - Título».", foreground="#777", font=("TkDefaultFont", 8))
        hint.grid(row=7, column=1, columnspan=2, sticky="w")
        cb = ttk.Checkbutton(f, text="Colores del espectro y las partículas a partir del logo", variable=self.colors_var)
        cb.grid(row=8, column=0, columnspan=3, sticky="w", pady=(10, 0))
        add_tooltip("Toma los colores más vivos del logo (o del fondo si no hay logo). Si la imagen es en blanco y negro, se mantienen los del estilo.", cb)

        buttons = ttk.Frame(f)
        buttons.grid(row=9, column=0, columnspan=3, sticky="e", pady=(14, 0))
        ttk.Button(buttons, text="Cancelar", command=self.destroy).pack(side="right")
        self.create_btn = ttk.Button(buttons, text="Crear proyecto", command=self._create, style="Accent.TButton")
        self.create_btn.pack(side="right", padx=(0, 8))
        self.bind("<Return>", lambda e: self._create())
        self.bind("<Escape>", lambda e: self.destroy())

        self._style_changed()
        if audio:
            self._audio_changed()

    def _file_row(self, f, row: int, label: str, var: tk.StringVar, types, help_text: str, on_pick=None) -> ttk.Label:
        lab = ttk.Label(f, text=label)
        lab.grid(row=row, column=0, sticky="w", pady=2, padx=(0, 10))
        entry = ttk.Entry(f, textvariable=var, width=44)
        entry.grid(row=row, column=1, sticky="ew", pady=2)

        def pick():
            path = filedialog.askopenfilename(parent=self, filetypes=types)
            if path:
                var.set(path)
                if on_pick:
                    on_pick()

        ttk.Button(f, text="Elegir…", command=pick).grid(row=row, column=2, padx=(6, 0), pady=2)
        if on_pick:
            entry.bind("<FocusOut>", lambda e: on_pick())
        lab._tips = [Tooltip(lab, help_text), Tooltip(entry, help_text)]  # type: ignore[attr-defined]
        return lab

    def _style_changed(self) -> None:
        tpl = TEMPLATES[self.style_var.get()]
        self.desc.configure(text=tpl.description)
        self.logo_label.configure(text="Portada" if tpl.key == "monstercat" else "Logo")
        for tip in self.logo_label._tips:  # type: ignore[attr-defined]
            tip.text = tpl.logo_label + ". Opcional."

    def _audio_changed(self) -> None:
        """Rellena artista y título desde el nombre del archivo, sin pisar lo que el usuario haya escrito."""
        artist, title = guess_artist_title(self.audio_var.get().strip())
        if self.artist_var.get() in ("", self._auto_names[0]):
            self.artist_var.set(artist)
        if self.title_var.get() in ("", self._auto_names[1]):
            self.title_var.set(title)
        self._auto_names = (artist, title)

    def _create(self) -> None:
        audio = self.audio_var.get().strip()
        if not audio or not Path(audio).is_file():
            messagebox.showwarning("Falta la canción", "Elige un archivo de audio válido.", parent=self)
            return
        for label, var in (("logo", self.logo_var), ("imagen de fondo", self.bg_var)):
            path = var.get().strip()
            if path and not Path(path).is_file():
                messagebox.showwarning("Archivo no encontrado", f"No existe el archivo de {label}:\n{path}", parent=self)
                return
        key = self.style_var.get()
        output = self.output or str(Path(audio).with_name(f"{Path(audio).stem}_{key}.mp4"))
        try:
            project = make_from_template(
                key, audio, logo=self.logo_var.get().strip() or None, background=self.bg_var.get().strip() or None,
                artist=self.artist_var.get(), title=self.title_var.get(), match_colors=bool(self.colors_var.get()), output=output,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("No se pudo crear el proyecto", str(exc), parent=self)
            return
        self.result = project
        self.destroy()
        self.on_create(project)
