"""Ayuda de los campos de los formularios: textos para las ayudas emergentes y rangos de los deslizadores.

La explicación de un campo sale, por orden: del docstring del campo en `config.py` (el más específico), de
`HELP_BY_MODEL["Modelo.campo"]` y de `HELP["campo"]`. Las medidas "en px" se dan a 1080p y se escalan con la
resolución del video.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

HELP: dict[str, str] = {
    # ---- comunes de capas y efectos
    "enabled": "Desactívalo para ocultar este elemento sin borrarlo.",
    "opacity": "Transparencia: 1 = opaco, 0 = invisible.",
    "blend": "Cómo se mezcla con lo de debajo. normal tapa; add y screen suman luz (ideal para brillos y partículas).",
    "position": "Centro del elemento en el lienzo: x, y entre 0 y 1 (0, 0 = esquina superior izquierda). También puedes arrastrarlo en la vista previa.",
    "glow": "Intensidad del resplandor alrededor de las formas. 0 = sin resplandor.",
    "glow_radius": "Tamaño del resplandor en px.",
    "start": "Segundo en el que aparece. Vacío = desde el principio.",
    "end": "Segundo en el que desaparece. Vacío = hasta el final.",
    "animate_in": "Animación de entrada al aparecer.",
    "animate_out": "Animación de salida al desaparecer.",
    "in_duration": "Duración de la animación de entrada, en segundos.",
    "out_duration": "Duración de la animación de salida, en segundos.",
    "easing": "Curva de la animación: ease_out frena al final, back se pasa y vuelve, bounce rebota.",
    "trigger": "Qué lo dispara: always (siempre), beat (golpes), kick (bombo), bass (graves), energy (volumen), drop (drops), treble (agudos).",
    "threshold": "Fuerza mínima del disparador para que actúe (0 = cualquier golpe, 0.9 = sólo los más fuertes).",
    "intensity": "Fuerza del efecto: 1 = normal, 2 = el doble.",
    "pulse_trigger": "Qué hace latir el elemento: kick (bombo), bass, beat...",
    "react_trigger": "Qué hace reaccionar el brillo: bass, energy, kick...",
    "shake_trigger": "Qué hace vibrar el fondo: kick, bass, beat...",
    "burst_trigger": "Qué lanza cada ráfaga de partículas: beat (cada golpe) o kick (sólo el bombo).",
    "seed": "Semilla aleatoria: cambia el número para otra distribución con el mismo aspecto.",
    "colors": "Colores del degradado. Usa palette para tomar los colores de la sección actual.",
    "color": "Color en formato #RRGGBB o #RRGGBBAA (con transparencia).",
    "type": "Tipo de elemento.",
    "style": "Forma de dibujarlo.",
    "rounded": "Extremos redondeados.",
    "mirror": "Refleja el dibujo de forma simétrica.",
    "bands": "Número de barras del espectro. Vacío = las bandas del análisis de audio.",
    "gradient": "Cómo se reparte el degradado de colores.",
    "thickness": "Grosor de la línea en px.",
    "rotation": "Giro en grados.",
    "rotation_speed": "Giro continuo en grados por segundo (negativo = al revés).",
    "pulse": "Cuánto crece al ritmo (0.1 = 10 % más grande en cada golpe).",
    "shake": "Vibración en px con cada bombo.",
    "shadow": "Opacidad de la sombra (0 = sin sombra).",
    "shadow_blur": "Desenfoque de la sombra en px.",
    "shadow_offset": "Desplazamiento de la sombra en px: x, y.",
    "font": "Fuente del texto. Elige una de la lista o pulsa … para usar un archivo .ttf u .otf.",
    "anchor": "Qué punto del elemento se coloca en la posición: el centro o un borde o esquina.",
    "file": "Archivo de imagen (png, jpg, webp...).",
    "image": "Imagen de fondo (png, jpg, webp...).",
    "video": "Video de fondo (mp4, mov, webm...). Su sonido se ignora.",
    "path": "Archivo de video que se generará.",
    "text": "Texto que se muestra. Usa \\n para un salto de línea.",
    # ---- salida
    "width": "Ancho en px.",
    "height": "Alto en px.",
    "fps": "Imágenes por segundo: 60 se ve más fluido; 30 renderiza en la mitad de tiempo.",
    "bitrate": "Calidad del video: 16M es muy buena para 1080p; súbelo a 40M para 4K.",
    "audio_bitrate": "Calidad del audio (320k = máxima en AAC).",
    # ---- audio
    "duration": "Segundos de canción que se usan. Vacío = hasta el final.",
    "fmin": "Frecuencia más grave que se muestra, en Hz.",
    "fmax": "Frecuencia más aguda que se muestra, en Hz.",
    "fft_size": "Detalle del análisis: más alto distingue mejor los graves pero reacciona algo más lento.",
    "gain": "Amplifica el espectro: súbelo si las barras se mueven poco.",
    "beat_sensitivity": "Sensibilidad a los golpes: más alto detecta más beats.",
    "min_beat_interval": "Tiempo mínimo entre dos beats, en segundos (evita dobles detecciones).",
    "attack": "Rapidez con la que suben las barras (1 = instantáneo).",
    "release": "Rapidez con la que bajan las barras (más bajo = caen más despacio).",
    # ---- fondo
    "angle": "Ángulo del degradado en grados (90 = de arriba abajo).",
    "image_fit": "cover recorta para llenar la pantalla; contain deja bandas; stretch deforma.",
    "video_speed": "Velocidad del video de fondo (2 = el doble de rápido).",
    "blur": "Desenfoque del fondo en px.",
    "darken": "Oscurece el fondo (0 = nada, 0.5 = a la mitad) para que resalte el espectro.",
    # ---- barras
    "gap": "Separación entre barras, como fracción del hueco de cada una (0 = pegadas).",
    "min_height": "Altura mínima de cada barra en silencio, como fracción del alto del video.",
    "segment_height": "Alto de cada segmento en px (estilo segments).",
    "bass_boost": "Aumenta todas las barras con los graves (0 = desactivado).",
    "baseline": "Dibuja una línea base bajo las barras.",
    "symmetric": "Espectro espejado izquierda/derecha, con los graves en el centro.",
    # ---- círculo
    "radius": "Radio del círculo, como fracción del lado menor del video.",
    "length": "Largo máximo de las barras del círculo, como fracción del lado menor.",
    "inner": "Las barras apuntan hacia dentro del círculo.",
    "ring": "Dibuja el aro del círculo.",
    "ring_thickness": "Grosor del aro en px.",
    "ring_color": "Color del aro. Vacío = el primer color del degradado.",
    "rings": "Número de anillos concéntricos (1 a 4).",
    "ring_spread": "Separación entre anillos.",
    # ---- forma de onda
    "amplitude": "Altura de la onda, como fracción del alto del video.",
    "samples": "Puntos de la onda: más = más detalle.",
    "smooth": "Suavizado de la onda (1 = sin suavizar).",
    # ---- partículas
    "count": "Partículas flotando todo el tiempo.",
    "burst": "Partículas que salen en cada ráfaga.",
    "burst_threshold": "Fuerza mínima del golpe para lanzar una ráfaga (0 = todos).",
    "size": "Tamaño.",
    "size_variance": "Variación de tamaño entre partículas.",
    "speed": "Velocidad de las partículas flotantes en px por segundo.",
    "burst_speed": "Velocidad de salida de las ráfagas en px por segundo.",
    "energy_speed": "Cuánto acelera el movimiento cuando la música sube de volumen.",
    "direction": "Hacia dónde se mueven.",
    "emitter": "De dónde salen: toda la pantalla, el centro, un anillo, abajo o arriba.",
    "emitter_radius": "Radio del anillo emisor, como fracción del lado menor.",
    "gravity": "Atracción hacia abajo (negativo = hacia arriba).",
    "lifetime": "Segundos que dura cada partícula de una ráfaga.",
    "shape": "Forma.",
    "react_size": "Cuánto crecen con los graves.",
    "twinkle": "Parpadeo de las partículas (0 = fijas).",
    # ---- imagen
    "aspect": "Proporción ancho/alto. Vacío = la de la imagen.",
    "fit": "cover recorta para llenar la forma; contain la encaja entera.",
    "focus": "Parte de la imagen que se conserva al recortar: x, y entre 0 y 1.",
    "corner_radius": "Radio de las esquinas redondeadas en px.",
    "border": "Grosor del borde en px (0 = sin borde).",
    "border_color": "Color del borde.",
    # ---- texto
    "align": "Alineación horizontal de las líneas.",
    "valign": "Alineación vertical respecto a la posición.",
    "max_width": "Ancho máximo antes de partir líneas, como fracción del ancho del video. Vacío = sin límite.",
    "line_spacing": "Interlineado (1 = justo).",
    "letter_spacing": "Espacio extra entre letras en px.",
    "uppercase": "Mostrar todo en mayúsculas.",
    "stroke_width": "Contorno de las letras en px (0 = sin contorno).",
    "stroke_color": "Color del contorno.",
    "box_color": "Color de una caja detrás del texto. Vacío = sin caja.",
    "box_padding": "Margen de la caja alrededor del texto, en px.",
    "box_radius": "Esquinas redondeadas de la caja, en px.",
    # ---- barra de progreso
    "bg_color": "Color de la parte aún no reproducida.",
    "show_time": "Muestra el tiempo transcurrido y el total.",
    # ---- efectos
    "block_shift": "Desplazamiento de los bloques del glitch.",
    "rgb_split": "Separación de los canales rojo, verde y azul.",
    "scanlines": "Líneas de barrido durante el glitch.",
    "noise": "Ruido de imagen durante el glitch.",
    "blocks": "Número de bloques que se desplazan.",
    "probability": "Probabilidad de que cada golpe produzca glitch (1 = siempre).",
    "invert": "Probabilidad de invertir los colores de un bloque.",
    "strength": "Fuerza del efecto.",
    "amount": "Cantidad del efecto.",
    "softness": "Suavidad del borde de la viñeta.",
    "hue_speed": "Rotación continua del tono en grados por segundo.",
    "hue_react": "Cambio de tono con el volumen.",
    "saturation": "Saturación (1 = normal, 0 = blanco y negro).",
    "contrast": "Contraste (1 = normal).",
    "brightness": "Brillo extra (0 = normal).",
    "posterize": "Reduce los colores a este número de niveles (0 = desactivado).",
    "segments": "Número de copias del caleidoscopio.",
    "axis": "Eje del espejo del caleidoscopio.",
    "spacing": "Separación entre líneas en px.",
    "darkness": "Oscuridad de las líneas.",
    # ---- secciones
    "palette": "Colores de las capas con colors = palette en esta sección.",
    "background_colors": "Colores del fondo en esta sección.",
    "transition": "Segundos de transición de colores e intensidad con la sección anterior.",
    "effects": "Efectos permitidos en esta sección (por nombre o tipo). Vacío = todos.",
    "layers": "Capas permitidas en esta sección (por nombre o tipo). Vacío = todas.",
}

HELP_BY_MODEL: dict[str, str] = {
    "OutputConfig.width": "Ancho del video en px (1920 = Full HD, 3840 = 4K; 1080 para vertical).",
    "OutputConfig.height": "Alto del video en px (1080 = Full HD, 2160 = 4K; 1920 para vertical).",
    "AudioConfig.start": "Segundo de la canción en el que empieza el video.",
    "AudioConfig.bands": "Número de bandas de frecuencia del análisis (barras del espectro por defecto).",
    "BarsLayer.width": "Ancho que ocupa el espectro, como fracción del ancho del video.",
    "BarsLayer.height": "Altura máxima de las barras, como fracción del alto del video.",
    "BarsLayer.gradient": "index: color según la posición de la barra; height: según su altura.",
    "CircleLayer.gradient": "angle: color según el ángulo; value: según la altura de cada barra.",
    "CircleLayer.rotation": "Ángulo en el que empieza el espectro (-90 = arriba).",
    "WaveformLayer.width": "Ancho de la onda, como fracción del ancho del video.",
    "WaveformLayer.radius": "Radio de la onda circular, como fracción del lado menor.",
    "ParticlesLayer.size": "Tamaño de las partículas en px.",
    "ImageLayer.size": "Tamaño del lado mayor, como fracción del lado menor del video.",
    "ImageLayer.shape": "original, cuadrada, redonda o con esquinas redondeadas.",
    "ImageLayer.rotation": "Giro de la imagen en grados.",
    "TextLayer.size": "Alto de la letra, como fracción del alto del video (0.07 = 7 %).",
    "TextLayer.color": "Color del texto.",
    "ProgressLayer.width": "Largo de la barra, como fracción del ancho del video.",
    "ProgressLayer.color": "Color de la parte ya reproducida.",
    "ProgressLayer.thickness": "Grosor de la barra en px.",
    "BloomEffect.radius": "Tamaño del halo de luz en px.",
    "BloomEffect.threshold": "Brillo a partir del cual una zona emite halo (más bajo = más zonas brillan).",
    "BloomEffect.strength": "Intensidad del halo.",
    "ChromaticEffect.amount": "Separación de los colores en px.",
    "ShakeEffect.amount": "Vibración de toda la imagen en px.",
    "ShakeEffect.rotation": "Giro máximo de la vibración en grados.",
    "ShakeEffect.zoom": "Zoom en cada golpe (0.03 = 3 %).",
    "VignetteEffect.strength": "Oscuridad de los bordes.",
    "PixelateEffect.size": "Tamaño de los píxeles gruesos en px.",
    "StrobeEffect.color": "Color del destello.",
    "StrobeEffect.intensity": "Fuerza del destello (0 a 1).",
    "RadialBlurEffect.amount": "Fuerza del desenfoque hacia el centro.",
    "RadialBlurEffect.samples": "Calidad del desenfoque: más es más suave pero más lento.",
    "FilmGrainEffect.amount": "Cantidad de grano.",
    "SectionConfig.name": "Nombre de la sección (p. ej. drop); las capas y efectos pueden limitarse a ella.",
    "SectionConfig.start": "Segundo en el que empieza la sección.",
    "SectionConfig.intensity": "Escala resplandor, pulsos, partículas y efectos en esta sección (1 = normal).",
    "ColorEffect.gamma": "Curva de brillo (menos de 1 aclara los tonos oscuros).",
    "GlitchEffect.scanlines": "Líneas de barrido durante el glitch.",
}

# Rangos para los deslizadores: (mínimo, máximo). Si el campo tiene límites en config.py, mandan esos.
RANGES: dict[str, tuple[float, float]] = {
    "opacity": (0.0, 1.0), "glow": (0.0, 2.0), "glow_radius": (0.0, 80.0),
    "in_duration": (0.0, 5.0), "out_duration": (0.0, 5.0), "slide_distance": (0.0, 0.6),
    "threshold": (0.0, 0.99), "intensity": (0.0, 3.0), "pulse": (0.0, 0.5),
    "rotation": (-180.0, 180.0), "rotation_speed": (-180.0, 180.0), "shake": (0.0, 60.0),
    "shadow": (0.0, 1.0), "shadow_blur": (0.0, 80.0), "thickness": (1.0, 30.0),
    # fondo
    "angle": (0.0, 360.0), "blur": (0.0, 60.0), "darken": (0.0, 1.0), "zoom": (1.0, 1.6),
    "shake_rotation": (0.0, 10.0), "react": (0.0, 1.0), "video_speed": (0.1, 4.0),
    # audio
    "gain": (0.2, 4.0), "gamma": (0.3, 3.0), "beat_sensitivity": (0.2, 3.0), "min_beat_interval": (0.05, 0.6),
    "spatial_smoothing": (0.0, 4.0),
    # barras y círculo
    "width": (0.05, 1.0), "height": (0.02, 1.0), "min_height": (0.0, 0.05), "segment_height": (2.0, 40.0),
    "bass_boost": (0.0, 2.0), "radius": (0.02, 0.6), "length": (0.0, 0.6), "ring_thickness": (0.0, 30.0),
    "ring_spread": (0.0, 0.3), "amplitude": (0.0, 0.6), "smooth": (1, 31), "samples": (32, 2048),
    # partículas
    "count": (0, 2000), "burst": (0, 400), "burst_threshold": (0.0, 1.0), "size_variance": (0.0, 10.0),
    "speed": (0.0, 400.0), "burst_speed": (0.0, 1500.0), "energy_speed": (0.0, 10.0),
    "emitter_radius": (0.0, 0.6), "gravity": (-300.0, 300.0), "lifetime": (0.2, 8.0),
    "react_size": (0.0, 4.0), "twinkle": (0.0, 1.0),
    # imagen y texto
    "corner_radius": (0.0, 200.0), "border": (0.0, 30.0), "line_spacing": (0.6, 2.5),
    "letter_spacing": (-10.0, 40.0), "stroke_width": (0.0, 20.0), "box_padding": (0.0, 80.0),
    "box_radius": (0.0, 80.0), "max_width": (0.1, 1.0),
    # efectos
    "block_shift": (0.0, 3.0), "rgb_split": (0.0, 4.0), "scanlines": (0.0, 1.0), "noise": (0.0, 1.0),
    "blocks": (0, 40), "probability": (0.0, 1.0), "invert": (0.0, 1.0), "strength": (0.0, 3.0),
    "amount": (0.0, 40.0), "softness": (0.0, 1.0), "hue_speed": (-180.0, 180.0), "hue_react": (0.0, 360.0),
    "saturation": (0.0, 3.0), "contrast": (0.0, 3.0), "brightness": (-0.5, 0.5), "posterize": (0, 16),
    "spacing": (2, 12), "darkness": (0.0, 1.0), "transition": (0.0, 5.0),
}

RANGES_BY_MODEL: dict[str, tuple[float, float]] = {
    "ParticlesLayer.size": (0.5, 20.0),
    "ImageLayer.size": (0.02, 1.0),
    "TextLayer.size": (0.01, 0.4),
    "PixelateEffect.size": (2, 80),
    "BloomEffect.radius": (2.0, 120.0),
    "BloomEffect.strength": (0.0, 3.0),
    "ShakeEffect.amount": (0.0, 80.0),
    "ShakeEffect.rotation": (0.0, 10.0),
    "ShakeEffect.zoom": (0.0, 0.2),
    "RadialBlurEffect.amount": (0.0, 0.4),
    "RadialBlurEffect.samples": (2, 24),
    "FilmGrainEffect.amount": (0.0, 0.4),
    "ChromaticEffect.amount": (0.0, 20.0),
    "StrobeEffect.intensity": (0.0, 1.0),
    "VignetteEffect.strength": (0.0, 1.0),
    "SmoothingConfig.attack": (0.01, 1.0),
    "SmoothingConfig.release": (0.01, 1.0),
    "AudioConfig.tilt": (0.0, 1.0),
    "AudioConfig.dynamic_range": (10.0, 90.0),
}

# Campos numéricos que no deben llevar deslizador aunque tengan nombre conocido (dimensiones del video, etc.)
NO_SLIDER = {"OutputConfig.width", "OutputConfig.height", "OutputConfig.fps", "OutputConfig.workers"}


def _model_names(model_cls: type[BaseModel]):
    for cls in model_cls.__mro__:
        if isinstance(cls, type) and issubclass(cls, BaseModel) and cls is not BaseModel:
            yield cls.__name__


def field_help(model_cls: type[BaseModel], name: str) -> Optional[str]:
    """Explicación de un campo para su ayuda emergente (None si no hay)."""
    info = model_cls.model_fields.get(name)
    if info is not None and info.description:
        return " ".join(info.description.split())
    for cls_name in _model_names(model_cls):
        text = HELP_BY_MODEL.get(f"{cls_name}.{name}")
        if text:
            return text
    return HELP.get(name)


def _constraints(model_cls: type[BaseModel], name: str) -> tuple[Optional[float], Optional[float]]:
    info = model_cls.model_fields.get(name)
    lo = hi = None
    if info is None:
        return lo, hi
    for meta in info.metadata:
        for attr, is_lo in (("ge", True), ("gt", True), ("le", False), ("lt", False)):
            v = getattr(meta, attr, None)
            if v is not None:
                if is_lo:
                    lo = float(v)
                else:
                    hi = float(v)
    return lo, hi


def slider_range(model_cls: type[BaseModel], name: str) -> Optional[tuple[float, float]]:
    """(mínimo, máximo) del deslizador de un campo numérico, o None si no debe tener deslizador."""
    names = list(_model_names(model_cls))
    if any(f"{n}.{name}" in NO_SLIDER for n in names):
        return None
    rng = None
    for n in names:
        if f"{n}.{name}" in RANGES_BY_MODEL:
            rng = RANGES_BY_MODEL[f"{n}.{name}"]
            break
    if rng is None:
        rng = RANGES.get(name)
    lo, hi = _constraints(model_cls, name)
    if rng is None and lo is not None and hi is not None:
        rng = (lo, hi)
    if rng is None:
        return None
    a, b = float(rng[0]), float(rng[1])
    if lo is not None:
        a = max(a, lo)
    if hi is not None:
        b = min(b, hi)
    return (a, b) if b > a else None
