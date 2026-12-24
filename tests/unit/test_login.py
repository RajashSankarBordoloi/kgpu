"""The end of `kgpu login`: whether it worked, what the user has, and what to do next."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from kgpu import auth, cli, kaggle_client
from kgpu.errors import AuthError, NetworkError

USER = SimpleNamespace(username="alice", method="OAUTH")


def _hours_left(hours: float) -> Any:
    week = timedelta(hours=30)
    return SimpleNamespace(remaining=timedelta(hours=hours), allowed=week, refresh_at=datetime.now(UTC))


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "load_credentials", lambda *a, **k: USER)
    monkeypatch.setattr(kaggle_client, "Kaggle", lambda creds: SimpleNamespace(quota=lambda: _hours_left(25.1)))


def test_it_says_what_you_have_and_what_to_do_next(signed_in: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["login", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "Already signed in as alice" in out and "25.1 of 30 left this week" in out
    assert "kgpu init my-project" in out and "kgpu try train.py" in out and "verified phone number" in out
    assert max(map(len, out.splitlines())) <= 80


def test_the_first_time_kaggles_page_opens(
    signed_in: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def nothing(*a: Any, **k: Any) -> Any:
        raise AuthError("not signed in")

    monkeypatch.setattr(auth, "load_credentials", nothing)
    monkeypatch.setattr(auth, "browser_login", lambda no_browser=False: USER)
    assert cli.main(["login", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "Signed in as alice" in out and "Already" not in out


def test_without_the_hours_the_sign_in_still_counts(
    signed_in: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def offline() -> Any:
        raise NetworkError("no internet")

    monkeypatch.setattr(kaggle_client, "Kaggle", lambda creds: SimpleNamespace(quota=offline))
    assert cli.main(["login", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "signed in as alice" in out and "GPU hours" not in out and "kgpu try" in out


def test_programs_get_a_line_of_json(signed_in: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["login", "--json"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "already signed in as alice" in [line.get("message") for line in lines]
