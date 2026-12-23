"""Ayuda emergente (tooltip) para widgets de Tkinter."""
from __future__ import annotations

import tkinter as tk
from typing import Optional

DELAY_MS = 450
WRAP_PX = 340


class Tooltip:
    """Muestra `text` junto al puntero cuando el ratón se queda quieto sobre `widget`."""

    def __init__(self, widget: tk.Misc, text: str):
        self.widget = widget
        self.text = text
        self._after: Optional[str] = None
        self._tip: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, event=None) -> None:
        self._cancel()
        try:
            self._after = self.widget.after(DELAY_MS, self._show)
        except tk.TclError:
            pass

    def _cancel(self) -> None:
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None

    def _show(self) -> None:
        self._after = None
        if self._tip is not None or not self.text:
            return
        try:
            x = self.widget.winfo_pointerx() + 14
            y = self.widget.winfo_pointery() + 18
            tip = tk.Toplevel(self.widget)
            tip.wm_overrideredirect(True)
            try:
                tip.attributes("-topmost", True)
            except tk.TclError:
                pass
            tk.Label(
                tip, text=self.text, justify="left", wraplength=WRAP_PX, background="#ffffe8", foreground="#222",
                relief="solid", borderwidth=1, padx=6, pady=4, font=("TkDefaultFont", 9),
            ).pack()
            tip.update_idletasks()
            # que no se salga de la pantalla por la derecha ni por abajo
            sw, sh = tip.winfo_screenwidth(), tip.winfo_screenheight()
            x = min(x, sw - tip.winfo_reqwidth() - 4)
            y = min(y, sh - tip.winfo_reqheight() - 4)
            tip.wm_geometry(f"+{max(x, 0)}+{max(y, 0)}")
            self._tip = tip
        except tk.TclError:
            self._tip = None

    def _hide(self, event=None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


def add_tooltip(text: Optional[str], *widgets: tk.Misc) -> None:
    if not text:
        return
    for w in widgets:
        Tooltip(w, text)
