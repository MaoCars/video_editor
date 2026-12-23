"""Aviso de versión nueva (sin red: la respuesta de GitHub se simula)."""
import io
import json

import pytest

from musicviz import update


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSICVIZ_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("MUSICVIZ_NO_UPDATE_CHECK", raising=False)
    return tmp_path


@pytest.mark.parametrize("latest,current,newer", [
    ("v0.3.0", "0.2.1", True), ("0.2.10", "0.2.9", True), ("v0.2.1", "0.2.1", False),
    ("v0.2.0", "0.2.1", False), ("v1.0.0-beta", "0.9.9", True), ("nightly", "0.2.1", False),
])
def test_is_newer(latest, current, newer):
    assert update.is_newer(latest, current) is newer


def test_check_uses_cache_for_a_day(cfg):
    calls = []

    def fetch():
        calls.append(1)
        return {"version": "9.0.0", "url": "https://example.invalid/r", "name": "musicviz 9"}

    clock = [1000.0]
    info, ok = update.check_for_update("0.2.1", fetch=fetch, now=lambda: clock[0])
    assert ok and info["version"] == "9.0.0" and len(calls) == 1
    clock[0] += 3600  # una hora después: no vuelve a consultar, pero sigue avisando
    info, _ = update.check_for_update("0.2.1", fetch=fetch, now=lambda: clock[0])
    assert info["version"] == "9.0.0" and len(calls) == 1
    clock[0] += 25 * 3600  # al día siguiente sí consulta
    update.check_for_update("0.2.1", fetch=fetch, now=lambda: clock[0])
    assert len(calls) == 2
    # con la versión instalada al día no avisa
    assert update.check_for_update("9.0.0", fetch=fetch, now=lambda: clock[0])[0] is None


def test_check_respects_preference_and_failures(cfg):
    from musicviz.gui.settings import save_settings

    save_settings(check_updates=False)
    called = []
    assert update.check_for_update("0.1.0", fetch=lambda: called.append(1)) == (None, True) and not called
    # la búsqueda manual ignora la preferencia; sin red devuelve "no se pudo"
    assert update.check_for_update("0.1.0", force=True, fetch=lambda: None) == (None, False)


def test_fetch_latest_parses_github_response(monkeypatch):
    def fake_urlopen(req, timeout):
        assert req.full_url == update.LATEST_API and "musicviz/" in req.get_header("User-agent")
        body = {"tag_name": "v0.3.0", "html_url": "https://github.com/x/y/releases/tag/v0.3.0", "name": "musicviz 0.3.0", "draft": False, "prerelease": False}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(update.urllib.request, "urlopen", fake_urlopen)
    assert update.fetch_latest() == {"version": "0.3.0", "url": "https://github.com/x/y/releases/tag/v0.3.0", "name": "musicviz 0.3.0"}

    def offline(req, timeout):
        raise OSError("sin red")

    monkeypatch.setattr(update.urllib.request, "urlopen", offline)
    assert update.fetch_latest() is None
