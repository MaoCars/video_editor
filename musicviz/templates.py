"""Plantillas: un estilo completo (Trap Nation, NCS, Monstercat) al que sólo hay que darle el audio, el logo o la
portada, una imagen de fondo y el nombre del artista y de la canción.

Cada plantilla parte del preset del mismo nombre y coloca las imágenes donde ese estilo las lleva: el logo
redondo dentro del círculo del espectro (Trap Nation, NCS) o la portada cuadrada junto al título (Monstercat).
Opcionalmente toma los colores del espectro y de las partículas del logo para que todo combine.
"""
from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import ImageLayer, ProjectConfig
from .presets import load_preset


@dataclass(frozen=True)
class Template:
    key: str
    name: str
    description: str
    logo_label: str
    build: Callable[["TemplateInputs", ProjectConfig], None]


@dataclass
class TemplateInputs:
    audio: str
    logo: Optional[str] = None
    background: Optional[str] = None
    artist: str = ""
    title: str = ""
    match_colors: bool = True


# ---------------------------------------------------------------- utilidades
def guess_artist_title(audio: str) -> tuple[str, str]:
    """'Artista - Canción (Original Mix).mp3' -> ('Artista', 'Canción (Original Mix)'). Sin guion: ('', nombre)."""
    stem = Path(audio).stem if audio else ""
    stem = re.sub(r"[_]+", " ", stem).strip()
    for sep in (" - ", " – ", " — "):
        if sep in stem:
            artist, title = stem.split(sep, 1)
            return artist.strip(), title.strip()
    return "", stem


def _caption(inp: TemplateInputs, upper: bool = False) -> str:
    parts = [p for p in (inp.artist.strip(), inp.title.strip()) if p]
    text = " - ".join(parts) or "ARTISTA - TÍTULO"
    return text.upper() if upper else text


def palette_from_image(path: str, n: int = 3) -> list[str]:
    """Hasta `n` colores vivos y distintos de una imagen, aclarados para que luzcan en el espectro.

    Ignora negros, blancos y grises. Devuelve [] si la imagen no tiene color suficiente (p. ej. un logo blanco y
    negro): entonces la plantilla conserva sus colores propios.
    """
    from PIL import Image

    try:
        with Image.open(path) as im:
            img = im.convert("RGBA")
    except (OSError, ValueError):
        return []
    img.thumbnail((96, 96))
    arr = np.asarray(img)
    pixels = arr[arr[..., 3] > 128][:, :3]  # sólo la parte opaca del logo
    if len(pixels) == 0:
        return []
    quant = Image.fromarray(np.ascontiguousarray(pixels[None, :, :]), "RGB")
    pal_img = quant.quantize(colors=12, method=Image.Quantize.MEDIANCUT)
    palette = pal_img.getpalette() or []
    counts = sorted(pal_img.getcolors() or [], reverse=True)
    total = sum(c for c, _ in counts) or 1
    picked: list[tuple[float, float, float]] = []
    scored = []
    for count, idx in counts:
        r, g, b = (palette[idx * 3 + k] / 255.0 for k in range(3))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s < 0.28 or v < 0.22:  # gris, negro o blanco
            continue
        if count / total < 0.03:  # mezclas de los bordes entre dos colores, detalles diminutos
            continue
        scored.append(((count / total) * (0.4 + s) * (0.4 + v), h, s, v))
    for _, h, s, v in sorted(scored, reverse=True):
        if all(min(abs(h - ph), 1 - abs(h - ph)) > 0.06 for ph, _, _ in picked):
            picked.append((h, s, v))
        if len(picked) == n:
            break
    out = []
    for h, s, v in picked:
        r, g, b = colorsys.hsv_to_rgb(h, max(s, 0.65), max(v, 0.9))
        out.append("#{:02x}{:02x}{:02x}".format(round(r * 255), round(g * 255), round(b * 255)))
    return out


def _colors(inp: TemplateInputs) -> list[str]:
    if not inp.match_colors:
        return []
    for source in (inp.logo, inp.background):
        if source:
            cols = palette_from_image(source)
            if len(cols) >= 2 or (len(cols) == 1 and source == inp.logo):
                return cols
    return []


def _background_image(project: ProjectConfig, image: str, *, blur: float, darken: float, zoom: float, pulse: float,
                      shake: float = 0.0, shake_rotation: float = 0.0, react: float = 0.1) -> None:
    project.background = project.background.model_copy(update={
        "type": "image", "image": image, "image_fit": "cover", "blur": blur, "darken": darken, "zoom": zoom,
        "pulse": pulse, "pulse_trigger": "kick", "shake": shake, "shake_trigger": "kick",
        "shake_rotation": shake_rotation, "react": react, "react_trigger": "kick",
    })


def _layers_of(project: ProjectConfig, kind: str) -> list[int]:
    return [i for i, layer in enumerate(project.layers) if layer.type == kind]


# ---------------------------------------------------------------- estilos
def _trap_nation(inp: TemplateInputs, p: ProjectConfig) -> None:
    circles = _layers_of(p, "circle")  # ondas de atrás hacia delante; la última es la blanca
    circle = p.layers[circles[0]]
    cols = _colors(inp)
    if cols:
        # las ondas de color toman los colores del logo; la delantera sigue blanca
        for k, i in enumerate(circles[:-1] if len(circles) > 1 else circles):
            p.layers[i] = p.layers[i].model_copy(update={"colors": [cols[k % len(cols)]]})
        for i in _layers_of(p, "particles"):
            p.layers[i] = p.layers[i].model_copy(update={"colors": cols + ["#ffffff"]})
    if inp.background:
        # fondo difuminado y oscurecido que late y vibra con el bombo; el zoom evita ver los bordes al vibrar
        _background_image(p, inp.background, blur=4, darken=0.35, zoom=1.08, pulse=0.04, shake=8, shake_rotation=0.6, react=0.15)
    if inp.logo:
        # logo redondo dentro del aro, encima de las ondas y latiendo igual que ellas
        logo = ImageLayer(type="image", name="logo", file=inp.logo, shape="circle", size=round(2 * circle.radius * 0.97, 3),
                          position=circle.position, pulse=circle.pulse, pulse_trigger=circle.pulse_trigger, shadow=0.45, shadow_blur=40,
                          shadow_offset=(0.0, 0.0))
        p.layers.insert(circles[-1] + 1, logo)
    for i in _layers_of(p, "text"):
        p.layers[i] = p.layers[i].model_copy(update={"text": _caption(inp), "uppercase": True})


def _ncs(inp: TemplateInputs, p: ProjectConfig) -> None:
    circles = _layers_of(p, "circle")
    ring = p.layers[circles[0]]
    cols = _colors(inp)
    if cols:
        p.layers[circles[0]] = ring.model_copy(update={"colors": cols})
        for i in _layers_of(p, "waveform"):
            p.layers[i] = p.layers[i].model_copy(update={"colors": cols[:2] if len(cols) > 1 else cols})
        for i in _layers_of(p, "particles"):
            p.layers[i] = p.layers[i].model_copy(update={"colors": cols + ["#ffffff"]})
    images = bool(inp.logo or inp.background)
    if images:
        # el giro de tono de color cambiaría los colores de las fotos y del logo
        for i, eff in enumerate(p.effects):
            if eff.type == "color":
                p.effects[i] = eff.model_copy(update={"hue_speed": 0.0})
    if inp.background:
        _background_image(p, inp.background, blur=12, darken=0.5, zoom=1.04, pulse=0.02, react=0.1)
    text_i = _layers_of(p, "text")[0]
    if inp.logo:
        last_circle = circles[-1]
        logo = ImageLayer(type="image", name="logo", file=inp.logo, shape="circle", size=round(2 * ring.radius * 0.92, 3),
                          position=ring.position, pulse=ring.pulse, pulse_trigger=ring.pulse_trigger)
        p.layers.insert(last_circle + 1, logo)
        text_i = _layers_of(p, "text")[0]
        # con logo en el centro, el nombre va arriba
        p.layers[text_i] = p.layers[text_i].model_copy(update={"text": _caption(inp), "position": (0.5, 0.1), "size": 0.042,
                                                               "pulse": 0.0, "letter_spacing": 4})
    else:
        p.layers[text_i] = p.layers[text_i].model_copy(update={"text": _caption(inp)})


def _monstercat(inp: TemplateInputs, p: ProjectConfig) -> None:
    bars_i = _layers_of(p, "bars")[0]
    cols = _colors(inp)
    if cols:
        p.layers[bars_i] = p.layers[bars_i].model_copy(update={"colors": [cols[0]]})
        for i in _layers_of(p, "particles"):
            p.layers[i] = p.layers[i].model_copy(update={"colors": ["#ffffff", cols[0]]})
    if inp.background:
        _background_image(p, inp.background, blur=18, darken=0.55, zoom=1.02, pulse=0.0, react=0.06)
    texts = _layers_of(p, "text")
    title_i, artist_i = texts[0], texts[1]
    title = inp.title.strip() or "TÍTULO DE LA CANCIÓN"
    artist = inp.artist.strip() or "Artista"
    bars = p.layers[bars_i]
    left = round(0.5 - bars.width / 2, 4)  # borde izquierdo de las barras
    if inp.logo:
        # portada cuadrada bajo el extremo izquierdo de las barras y el texto a su derecha, alineado a la izquierda
        size = 0.2
        width_frac = size * min(p.output.width, p.output.height) / p.output.width
        cover = ImageLayer(type="image", name="portada", file=inp.logo, shape="square", size=size, anchor="top_left",
                           position=(left, 0.655), pulse=0.0, shadow=0.4, shadow_blur=24)
        p.layers.insert(artist_i + 1, cover)
        text_x = round(left + width_frac + 0.02, 4)
        p.layers[title_i] = p.layers[title_i].model_copy(update={"text": title.upper(), "align": "left", "position": (text_x, 0.72)})
        p.layers[artist_i] = p.layers[artist_i].model_copy(update={"text": artist.upper(), "align": "left", "position": (text_x, 0.8)})
    else:
        p.layers[title_i] = p.layers[title_i].model_copy(update={"text": title.upper()})
        p.layers[artist_i] = p.layers[artist_i].model_copy(update={"text": artist})


TEMPLATES: dict[str, Template] = {
    "trap_nation": Template(
        "trap_nation", "Trap Nation",
        "Logo redondo en el centro rodeado por el espectro circular, partículas que estallan con el bombo y la imagen de "
        "fondo difuminada que late y vibra con la música.",
        "Logo del artista (se recorta en círculo)", _trap_nation,
    ),
    "ncs": Template(
        "ncs", "NCS",
        "Anillo de espectro en neón con el logo en el centro, partículas que suben y una forma de onda abajo; fondo "
        "oscurecido y desenfocado.",
        "Logo del artista (se recorta en círculo)", _ncs,
    ),
    "monstercat": Template(
        "monstercat", "Monstercat",
        "Barras limpias de lado a lado, la portada cuadrada debajo a la izquierda con el título y el artista al lado, y "
        "barra de progreso.",
        "Portada del tema (se recorta en cuadrado)", _monstercat,
    ),
}


def make_from_template(
    key: str,
    audio: str,
    *,
    logo: Optional[str] = None,
    background: Optional[str] = None,
    artist: Optional[str] = None,
    title: Optional[str] = None,
    match_colors: bool = True,
    output: Optional[str] = None,
) -> ProjectConfig:
    """Proyecto listo para renderizar a partir de una plantilla. Artista y título salen del nombre del audio si faltan."""
    if key not in TEMPLATES:
        raise KeyError(f"Plantilla desconocida: {key!r}. Disponibles: {', '.join(TEMPLATES)}")
    g_artist, g_title = guess_artist_title(audio)
    inp = TemplateInputs(
        audio=audio, logo=logo or None, background=background or None,
        artist=g_artist if artist is None else artist, title=g_title if title is None else title, match_colors=match_colors,
    )
    project = load_preset(key, audio, output)
    TEMPLATES[key].build(inp, project)
    caption = " - ".join(x for x in (inp.artist, inp.title) if x)
    if caption:
        project.name = caption
    return ProjectConfig.model_validate(project.model_dump())  # revalida tras los cambios
