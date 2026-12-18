"""Kaggle login, delegated to Kaggle's own client library.

kgpu never reads or stores credentials itself. The official `kaggle` package resolves them in its documented
order: access token (KAGGLE_API_TOKEN or ~/.kaggle/access_token), legacy API key (kaggle.json or
KAGGLE_USERNAME/KAGGLE_KEY), then OAuth credentials from `kaggle auth login`. It also looks up the username.

Two behaviours of that package shape this module (both read in kaggle 2.2.5 source):
- importing `kaggle` runs `api.authenticate()` immediately, which makes a network call and prints help text to
  stdout when no login is found;
- `authenticate()` calls `exit(1)` on failure instead of raising.
So the import and any re-authentication run with output captured, and SystemExit is turned into AuthError.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any

from kgpu.errors import AuthError, NetworkError
from kgpu.redact import register_secret

LOGIN_HINT = "Run `kgpu login` (opens Kaggle's sign-in page), or see `kgpu doctor`."


@dataclass(frozen=True)
class Credentials:
    username: str
    method: str  # "ACCESS_TOKEN", "LEGACY_API_KEY" or "OAUTH", as reported by the kaggle package
    token: str | None = None
    key: str | None = None

    def __repr__(self) -> str:  # never show secrets, even in tracebacks
        return f"Credentials(username={self.username!r}, method={self.method!r})"


def _import_kaggle_api() -> Any:
    """Import the kaggle package silently and return its module-level, already-authenticated KaggleApi."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        import kaggle  # imported here on purpose: importing it performs the network login
    return kaggle.api


def _authenticate_again(api: Any) -> None:
    """Re-run the official authentication to surface why it failed. Raises AuthError or NetworkError."""
    import requests

    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            api.authenticate()
    except SystemExit:
        raise AuthError("No working Kaggle login was found on this computer.", LOGIN_HINT) from None
    except requests.RequestException as exc:
        raise NetworkError(
            "Could not reach Kaggle to check your login.",
            "Check your internet connection (and HTTPS_PROXY if you use a proxy), then try again.",
        ) from exc


def load_credentials() -> Credentials:
    """Return the active Kaggle credentials. Raises AuthError or NetworkError with a next step."""
    api = _import_kaggle_api()
    values = api.config_values
    if not values.get(api.CONFIG_NAME_USER) or not values.get(api.CONFIG_NAME_AUTH_METHOD):
        _authenticate_again(api)
        values = api.config_values
        if not values.get(api.CONFIG_NAME_USER):
            raise AuthError("Kaggle login found, but the username could not be determined.", LOGIN_HINT)
    token = values.get(api.CONFIG_NAME_TOKEN) or None
    key = values.get(api.CONFIG_NAME_KEY) or None
    register_secret(token)
    register_secret(key)
    return Credentials(
        username=str(values[api.CONFIG_NAME_USER]),
        method=str(values.get(api.CONFIG_NAME_AUTH_METHOD, "")),
        token=token,
        key=key,
    )


def browser_login(no_browser: bool = False) -> Credentials:
    """Run Kaggle's own OAuth sign-in flow (the one behind `kaggle auth login`), then return the credentials.

    Calls the kagglesdk flow directly because the CLI wrapper exits the process when already logged in.
    """
    from kagglesdk import KaggleCredentials, KaggleOAuth

    api = _import_kaggle_api()
    with api.build_kaggle_client() as client:
        if KaggleCredentials.load(client=client) is None:
            KaggleOAuth(client=client).authenticate(scopes=["resources.admin:*"], no_launch_browser=no_browser)
    _authenticate_again(api)
    return load_credentials()
