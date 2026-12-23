"""Ayudas emergentes y deslizadores de los formularios."""
import pytest

from musicviz.config import AudioConfig, BackgroundConfig, EffectConfig, LayerConfig, OutputConfig, SectionConfig, get_args_of_union
from musicviz.gui.fields import field_specs
from musicviz.gui.help import field_help, slider_range

MODELS = [OutputConfig, AudioConfig, BackgroundConfig, SectionConfig, *get_args_of_union(LayerConfig), *get_args_of_union(EffectConfig)]


def _all_specs():
    for model in MODELS:
        for spec in field_specs(model):
            if spec.kind == "model":
                for sub in field_specs(model.model_fields[spec.name].annotation):
                    yield model.model_fields[spec.name].annotation, sub
                continue
            yield model, spec


def test_every_form_field_has_help():
    missing = sorted({f"{m.__name__}.{s.name}" for m, s in _all_specs() if not field_help(m, s.name)})
    assert not missing, missing


def test_docstrings_win_over_generic_help():
    assert "Trap Nation" in field_help(BackgroundConfig, "pulse")  # docstring del campo en config.py
    assert "fracción del ancho" in field_help(get_args_of_union(LayerConfig)[0], "width")  # BarsLayer.width


def test_slider_ranges_contain_defaults_and_respect_limits():
    problems = []
    for model, spec in _all_specs():
        if spec.kind not in ("float", "int"):
            continue
        rng = slider_range(model, spec.name)
        if rng is None:
            continue
        lo, hi = rng
        default = model.model_fields[spec.name].default
        if isinstance(default, (int, float)) and not (lo <= default <= hi):
            problems.append(f"{model.__name__}.{spec.name}: {default} fuera de {rng}")
    assert not problems, problems


@pytest.mark.parametrize("model,name,expected", [
    (OutputConfig, "width", None),                          # las dimensiones del video no llevan deslizador
    (AudioConfig, "tilt", (0.0, 1.0)),                      # límites ge/le del modelo
    (get_args_of_union(LayerConfig)[0], "opacity", (0.0, 1.0)),
])
def test_slider_range_cases(model, name, expected):
    assert slider_range(model, name) == expected
