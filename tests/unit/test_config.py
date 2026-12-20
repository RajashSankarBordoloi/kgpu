from pathlib import Path

import pytest

from kgpu.config import KAGGLE_MAX_SESSION_S, load_settings, parse_duration
from kgpu.errors import UsageError


def test_defaults(tmp_path: Path) -> None:
    s = load_settings(tmp_path)
    assert s.time_limit_s == KAGGLE_MAX_SESSION_S and s.warn_margin_s == 600 and s.internet is True


def test_warn_margin_scales_with_short_limits(tmp_path: Path) -> None:
    assert load_settings(tmp_path, {"time_limit_s": 600}).warn_margin_s == 100
    assert load_settings(tmp_path, {"time_limit_s": 600, "warn_margin_s": 30}).warn_margin_s == 30


def test_precedence_flag_over_env_over_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "kgpu.toml").write_text("time_limit_s = 3600\nwarn_margin_s = 120\n")
    assert load_settings(tmp_path).time_limit_s == 3600
    monkeypatch.setenv("KGPU_TIME_LIMIT_S", "7200")
    assert load_settings(tmp_path).time_limit_s == 7200
    assert load_settings(tmp_path, {"time_limit_s": 1800}).time_limit_s == 1800
    assert load_settings(tmp_path).warn_margin_s == 120


def test_pyproject_tool_section(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\n[tool.kgpu]\ninternet = false\n')
    assert load_settings(tmp_path).internet is False


def test_unknown_key_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "kgpu.toml").write_text("tme_limit = 5\n")
    with pytest.raises(UsageError, match="Unknown setting"):
        load_settings(tmp_path)


def test_bad_bool_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGPU_INTERNET", "maybe")
    with pytest.raises(UsageError):
        load_settings(tmp_path)


def test_time_limit_bounds(tmp_path: Path) -> None:
    with pytest.raises(UsageError):
        load_settings(tmp_path, {"time_limit_s": KAGGLE_MAX_SESSION_S + 1})


@pytest.mark.parametrize(("text", "seconds"), [("90s", 90), ("45m", 2700), ("2h", 7200), ("1h30m", 5400), ("30", 30)])
def test_parse_duration(text: str, seconds: int) -> None:
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "2x", "0"])
def test_parse_duration_rejects(text: str) -> None:
    with pytest.raises(UsageError):
        parse_duration(text)


def test_gpu_retries_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kgpu.config import settings_template

    assert load_settings(tmp_path).gpu_retries == 2
    monkeypatch.setenv("KGPU_GPU_RETRIES", "0")
    assert load_settings(tmp_path).gpu_retries == 0
    for bad in ("6", "-1"):
        monkeypatch.setenv("KGPU_GPU_RETRIES", bad)
        with pytest.raises(UsageError, match="gpu_retries"):
            load_settings(tmp_path)
    assert "# gpu_retries = 2" in settings_template()
