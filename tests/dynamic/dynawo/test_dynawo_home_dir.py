"""
Tests for where the availability guard reads dynawo.homeDir.
"""

from gridfm_datakit.dynamic.dynawo import api


def _dynawo_home(tmp_path):
    home = tmp_path / "dynawo"
    home.mkdir()
    for launcher in api._dynawo_launchers():
        (home / launcher).parent.mkdir(parents=True, exist_ok=True)
        (home / launcher).write_text("")
    return home


def test_home_dir_variable_without_config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_powsybl_config_dir", lambda: tmp_path / "empty")
    monkeypatch.setenv("DYNAWO__HOME_DIR", str(_dynawo_home(tmp_path)))
    assert api._dynawo_unavailable_reason() is None


def test_home_dir_variable_overrides_config_file(tmp_path, monkeypatch):
    config_dir = tmp_path / "itools"
    config_dir.mkdir()
    (config_dir / "config.yml").write_text(
        f"dynawo:\n  homeDir: {_dynawo_home(tmp_path)}\n",
    )
    not_dynawo = tmp_path / "not_dynawo"
    not_dynawo.mkdir()
    monkeypatch.setattr(api, "_powsybl_config_dir", lambda: config_dir)
    monkeypatch.setenv("DYNAWO__HOME_DIR", str(not_dynawo))
    reason = api._dynawo_unavailable_reason()
    assert reason is not None
    assert "launcher" in reason
    assert "DYNAWO__HOME_DIR" in reason


def test_missing_config_file_names_the_variable(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_powsybl_config_dir", lambda: tmp_path / "empty")
    monkeypatch.delenv("DYNAWO__HOME_DIR", raising=False)
    reason = api._dynawo_unavailable_reason()
    assert reason is not None
    assert "DYNAWO__HOME_DIR is not set" in reason
