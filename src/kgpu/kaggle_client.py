"""The only module that talks to Kaggle.

Built on Kaggle's official SDK (`kagglesdk`, via the client the `kaggle` package builds for the active login).
kgpu adds what the SDK lacks (verified in kagglesdk 0.1.40 source):
- network timeouts: the SDK sends every request without one, so a stalled connection hangs forever;
- retries with full-jitter backoff for calls that are safe to repeat;
- plain-language errors with a next step;
- a log stream that reconnects after a drop and skips the lines already delivered.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import queue
import random
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, TypeVar

import requests
from requests.adapters import HTTPAdapter

from kgpu.auth import Credentials
from kgpu.errors import GpuSlotsBusyError, KaggleRefusedError, NetworkError, TooManyRequestsError, UsageError
from kgpu.events import parse_event
from kgpu.files import replace_file
from kgpu.kaggle_types import TERMINAL_STATES, KernelRef, LogLine, OwnItem, PushSpec, Quota
from kgpu.redact import redact

T = TypeVar("T")

LIST_PAGE_SIZE = 100  # the most Kaggle's list calls return per page


def _when(value: Any) -> str:
    return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else ""


GPU_SLOTS_FULL = "Maximum batch GPU session count"  # Kaggle's refusal of a 3rd GPU session
CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 90.0
LOG_WAIT_FOR_URL_S = 120  # server-side wait for a queued session's log URL (API caps it at 170 s)
STREAM_READ_TIMEOUT_S = LOG_WAIT_FOR_URL_S + 60.0
LOG_BEGINS_S = 20.0  # how long the log of a running job may take to arrive
LOG_QUIET_S = 10.0  # a job reports every 2 s: after this long without a line there is no more
RETRY_ATTEMPTS = 6
RETRY_BASE_S = 1.0
RETRY_CAP_S = 30.0

_read_timeout: contextvars.ContextVar[float] = contextvars.ContextVar("kgpu_read_timeout", default=READ_TIMEOUT_S)


class _DefaultTimeoutAdapter(HTTPAdapter):
    """Apply kgpu's timeouts to every request that does not set its own (requests' documented extension point)."""

    def send(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = (CONNECT_TIMEOUT_S, _read_timeout.get())
        return super().send(request, *args, **kwargs)


@contextlib.contextmanager
def _read_timeout_of(seconds: float) -> Iterator[None]:
    token = _read_timeout.set(seconds)
    try:
        yield
    finally:
        _read_timeout.reset(token)


def backoff_delay(attempt: int, base: float = RETRY_BASE_S, cap: float = RETRY_CAP_S) -> float:
    """Exponential backoff with full jitter: uniform(0, min(cap, base * 2**attempt)).

    Formula as implemented in the AWS Architecture Blog's own simulator (aws-samples/aws-arch-backoff-simulator).
    """
    return random.uniform(0.0, min(cap, base * 2.0**attempt))


# ---------------------------------------------------------------------------------------------------------------
# Result types


# ---------------------------------------------------------------------------------------------------------------
# Error translation

_STATUS_HINTS = {
    401: ("Kaggle rejected the login.", "Run `kgpu login` again."),
    403: ("Kaggle refused access to this resource.", "Check the owner/slug, and that the login is yours."),
    404: ("Kaggle could not find this resource.", "Check the name; `kgpu runs` lists runs in this project."),
}


def _server_message(exc: requests.HTTPError) -> str:
    resp = exc.response
    if resp is not None:
        with contextlib.suppress(ValueError):
            body = resp.json()
            if isinstance(body, dict) and body.get("message"):
                return str(body["message"])
    return str(exc)


def _translate(exc: requests.HTTPError) -> KaggleRefusedError:
    status = exc.response.status_code if exc.response is not None else 0
    message = redact(_server_message(exc))
    if "Maximum batch GPU session count" in message:
        return KaggleRefusedError(
            "Kaggle allows 2 GPU jobs at once, and 2 are already running.",
            "Wait for one to finish (`kgpu runs`), or stop one (`kgpu stop RUN`).",
        )
    if "must be less than 1 megabytes" in message:
        return KaggleRefusedError(
            "The code bundle is over Kaggle's 1 MB script limit.",
            "kgpu sends larger projects as a dataset automatically; please report this as a bug.",
        )
    if status == 429:
        return TooManyRequestsError(
            f"Kaggle rate limit: {message}", "Wait a few minutes and try again.", _retry_after(exc)
        )
    headline, hint = _STATUS_HINTS.get(status, (f"Kaggle refused the request (HTTP {status}).", None))
    return KaggleRefusedError(f"{headline} Kaggle said: {message}", hint, status=status)


def _retry_after(exc: requests.HTTPError) -> float | None:
    """The Retry-After header in seconds. It can also be a date (RFC 9110); that form is left alone."""
    said = exc.response.headers.get("Retry-After", "") if exc.response is not None else ""
    return float(said) if said.isdecimal() else None


def _server_time(resp: requests.Response) -> float:
    """When Kaggle answered, by its own clock: this computer's can be minutes off."""
    try:
        return parsedate_to_datetime(resp.headers["Date"]).timestamp()
    except (KeyError, ValueError):
        return time.time()


class _EmptyLogReply(Exception):
    """Kaggle answered a log request with HTTP 200 and no content."""


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, requests.ConnectionError | requests.Timeout):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


# ---------------------------------------------------------------------------------------------------------------


class Kaggle:
    """Typed, timeout-protected access to the Kaggle endpoints kgpu uses."""

    def __init__(self, creds: Credentials, sdk_client: Any | None = None) -> None:
        self.username = creds.username
        if sdk_client is None:
            from kaggle.api.kaggle_api_extended import KaggleApi

            sdk_client = KaggleApi.build_kaggle_client_with_params(
                args=[], username=creds.username, password=creds.key, api_token=creds.token
            )
            http = sdk_client.http_client()
            http._init_session()  # creates the requests.Session the SDK sends through (also used by the CLI)
            session = getattr(http, "_session", None)
            if not isinstance(session, requests.Session):
                raise RuntimeError("kagglesdk internals changed: no requests.Session to protect with timeouts")
            adapter = _DefaultTimeoutAdapter()
            session.mount("https://", adapter)
            session.mount("http://", adapter)
        self._sdk = sdk_client

    @property
    def _kernels(self) -> Any:
        return self._sdk.kernels.kernels_api_client

    # -- plumbing ---------------------------------------------------------------------------------------------

    def _call(self, fn: Callable[[], T], *, retry: bool) -> T:
        """Run one SDK call; retry transient failures when the call is safe to repeat."""
        attempts = RETRY_ATTEMPTS if retry else 1
        for attempt in range(attempts):
            try:
                return fn()
            except requests.HTTPError as exc:
                told = _retry_after(exc) or 0.0  # a longer wait than a retry's is for the caller to decide
                if retry and _is_transient(exc) and attempt + 1 < attempts and told <= RETRY_CAP_S:
                    time.sleep(max(told, backoff_delay(attempt)))
                    continue
                raise _translate(exc) from None
            except (requests.ConnectionError, requests.Timeout) as exc:
                if retry and attempt + 1 < attempts:
                    time.sleep(backoff_delay(attempt))
                    continue
                raise NetworkError(
                    "Could not reach Kaggle.", "Check your internet connection, then run the command again."
                ) from exc
        raise AssertionError("unreachable")

    # -- account ----------------------------------------------------------------------------------------------

    def quota(self) -> Quota:
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiGetAcceleratorQuotaStatisticsRequest,
        )

        r = self._call(
            lambda: self._kernels.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()),
            retry=True,
        )
        g = r.gpu_quota
        refresh = r.quota_refresh_time
        if refresh.tzinfo is None:  # the SDK returns a naive datetime for a "...Z" (UTC) timestamp
            refresh = refresh.replace(tzinfo=UTC)
        return Quota(
            used=g.time_used or timedelta(0),
            allowed=g.total_time_allowed or timedelta(0),
            reserved=g.time_reserved or timedelta(0),
            refresh_at=refresh,
        )

    # -- notebooks --------------------------------------------------------------------------------------------

    def current_version(self, ref: KernelRef) -> int | None:
        """Latest version number of a notebook, or None if it does not exist yet."""
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        req = ApiGetKernelRequest()
        req.user_name, req.kernel_slug = ref.owner, ref.slug
        try:
            r = self._call(lambda: self._kernels.get_kernel(req), retry=True)
        except KaggleRefusedError as exc:
            if exc.status in (403, 404):
                return None  # a private notebook that does not exist answers 403 or 404
            raise
        return int(r.metadata.current_version_number or 0) or None

    @staticmethod
    def save_request(spec: PushSpec) -> Any:
        """The SDK request that saves and runs one version (also the source of a chained job's own pushes)."""
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest

        req = ApiSaveKernelRequest()
        req.slug = str(spec.ref)
        req.new_title = spec.ref.slug  # Kaggle derives the slug from the title; they must match
        req.text = spec.code
        req.language = "python"
        req.kernel_type = "script"
        req.is_private = True
        req.enable_gpu = spec.gpu
        req.enable_internet = spec.internet
        req.dataset_data_sources = spec.dataset_sources
        req.kernel_data_sources = spec.kernel_sources
        req.competition_data_sources = spec.competition_sources
        req.model_data_sources = spec.model_sources
        if spec.gpu:
            req.machine_shape = "NvidiaTeslaT4"  # Kaggle's "GPU T4 x2" (CLI docs); other names silently fall back
        if spec.timeout_s:
            req.session_timeout_seconds = int(spec.timeout_s)
        if spec.docker_image:
            req.docker_image = spec.docker_image
        return req

    @classmethod
    def save_fields(cls, spec: PushSpec) -> dict[str, Any]:
        """The request as its JSON wire fields, without the code: what a chained job sends to push its successor."""
        fields: dict[str, Any] = cls.save_request(spec).to_dict()
        fields.pop("text", None)
        return fields

    def push(self, spec: PushSpec) -> int:
        """Save the code as a new version and start running it. Returns the version number.

        Not retried blindly (a repeat would start a second run). After a network failure the notebook's version
        number is re-read: if it moved past the version seen before the push, that push did land.
        """
        req = self.save_request(spec)
        before = self.current_version(spec.ref)
        try:
            r = self._call(lambda: self._kernels.save_kernel(req), retry=False)
        except NetworkError:
            after = self.current_version(spec.ref)
            if after is not None and (before is None or after > before):
                return after
            raise
        if r.error:
            if GPU_SLOTS_FULL in str(r.error):
                raise GpuSlotsBusyError(
                    "Kaggle is already running 2 GPU sessions for this account, its maximum.",
                    "Wait for one to end (`kgpu runs` lists yours), or stop one with `kgpu stop`.",
                )
            raise KaggleRefusedError(f"Kaggle did not accept the push: {redact(r.error)}")
        invalid = [
            *(r.invalid_dataset_sources or []),
            *(r.invalid_kernel_sources or []),
            *(r.invalid_competition_sources or []),
            *(r.invalid_model_sources or []),
        ]
        if invalid:
            raise UsageError(f"Kaggle does not recognise these inputs: {', '.join(map(str, invalid))}")
        return int(r.version_number)

    def status(self, ref: KernelRef, version: int) -> tuple[str, str]:
        """(state, failure message) of one version's session. States: QUEUED, RUNNING, COMPLETE, ERROR, ..."""
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

        req = ApiGetKernelSessionStatusRequest()
        req.user_name, req.kernel_slug, req.version_label = ref.owner, ref.slug, f"v{version}"
        r = self._call(lambda: self._kernels.get_kernel_session_status(req), retry=True)
        state = getattr(r.status, "name", str(r.status)).split(".")[-1]
        return state, redact(r.failure_message or "")

    def cancel(self, session_id: int) -> None:
        from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

        req = ApiCancelKernelSessionRequest()
        req.kernel_session_id = int(session_id)
        self._call(lambda: self._kernels.cancel_kernel_session(req), retry=True)  # cancelling twice is harmless

    # -- interactive sessions (kgpu shell) ------------------------------------------------------------------

    def ensure_shell_notebook(self, ref: KernelRef) -> None:
        """Create the empty notebook an interactive session needs, once. Saved without running (QUICK_SAVE)."""
        if self.current_version(ref) is not None:
            return
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
        from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

        cell: dict[str, Any] = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [],
        }
        kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
        notebook = {"cells": [cell], "metadata": {"kernelspec": kernelspec}, "nbformat": 4, "nbformat_minor": 5}
        req = ApiSaveKernelRequest()
        req.slug, req.new_title, req.text = str(ref), ref.slug, json.dumps(notebook)
        req.language, req.kernel_type, req.is_private = "python", "notebook", True
        req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
        r = self._call(lambda: self._kernels.save_kernel(req), retry=False)
        if r.error:
            raise KaggleRefusedError(f"Kaggle did not create {ref}: {redact(r.error)}")

    def start_session(self, ref: KernelRef, gpu: bool, internet: bool) -> tuple[int, str]:
        """Start an interactive session. -> (session id, known at once; the operation to wait on: the server
        takes ~15 s to be ready)."""
        from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest

        req = ApiCreateKernelSessionRequest()
        req.slug, req.language, req.kernel_type, req.enable_internet = str(ref), "python", "notebook", internet
        if gpu:
            req.machine_shape = "NvidiaTeslaT4"
        op = self._call(lambda: self._kernels.create_kernel_session(req), retry=False)
        if GPU_SLOTS_FULL in str(op.error or ""):
            raise GpuSlotsBusyError("Kaggle is already running 2 GPU sessions for this account, its maximum.")
        return int((op.metadata or {})["kernelSessionId"]), str(op.name)

    def session_url(self, operation: str, timeout_s: float = 300) -> tuple[str, str]:
        """Wait for a started session to be ready. -> (Jupyter API URL, browser URL). Both embed the session's
        access token: never log them."""
        from kagglesdk.common.types.operations_service import GetOperationRequest

        req = GetOperationRequest()
        req.name = operation
        deadline = time.monotonic() + timeout_s
        while True:
            op = self._call(lambda: self._sdk.common.operations_client.get_operation(req), retry=True)
            if op.done:
                if op.error:
                    raise KaggleRefusedError(f"Kaggle could not start the session: {redact(str(op.error.message))}")
                response = op.response or {}
                return str(response["jupyterUrl"]), str(response.get("tokenizedJupyterUrl") or response["jupyterUrl"])
            if time.monotonic() > deadline:
                raise NetworkError("The interactive session did not become ready in time.", "Try again later.")
            time.sleep(3)

    # -- logs -------------------------------------------------------------------------------------------------

    def _open_log_stream(self, ref: KernelRef, version: int) -> requests.Response:
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiGetKernelSessionLogsStreamRequest,
        )

        req = ApiGetKernelSessionLogsStreamRequest()
        req.user_name, req.kernel_slug, req.version_label = ref.owner, ref.slug, f"v{version}"
        req.wait_for_logs_url_seconds = LOG_WAIT_FOR_URL_S
        try:
            with _read_timeout_of(STREAM_READ_TIMEOUT_S):
                resp: requests.Response = self._kernels.get_kernel_session_logs_stream(req)
        except requests.exceptions.JSONDecodeError as exc:  # the SDK parses a JSON reply as it arrives
            if not exc.doc:
                raise _EmptyLogReply from exc
            raise requests.ConnectionError("Kaggle's log reply was not readable") from exc
        return resp

    @staticmethod
    def _events(resp: requests.Response) -> Iterator[dict[str, Any]]:
        """Yield {stream_name, time, data} events from a live SSE response or a finished session's JSON blob."""
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype.startswith("text/event-stream"):
            # Event streams are UTF-8 by definition (WHATWG HTML, server-sent events), and Kaggle's declares no
            # charset, for which requests would pick ISO-8859-1: decode the bytes ourselves.
            for item in resp.iter_lines():
                raw = item.decode("utf-8", "replace")
                if not raw.startswith("data:"):
                    continue
                payload = raw[5:].lstrip()
                if payload == "END_OF_LOG":
                    return
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    event = {"data": payload}
                yield event if isinstance(event, dict) else {"data": str(event)}
            raise requests.ConnectionError("log stream closed before END_OF_LOG")
        try:
            body = json.loads(resp.text)
        except ValueError:
            body = [{"data": line} for line in resp.text.splitlines() if line]
        for event in body if isinstance(body, list) else [body]:
            if isinstance(event, dict):
                yield event

    def stream_logs(
        self,
        ref: KernelRef,
        version: int,
        *,
        max_failures: int = 8,
        on_open: Callable[[float], None] | None = None,
    ) -> Iterator[LogLine]:
        """Yield the session's log lines live, until the session's log ends. `on_open` gets the time on Kaggle's clock
        whenever the log is opened.

        After a dropped connection the stream is reopened; Kaggle replays it from the start (stated in the
        official CLI's source, re-checked by kgpu's live tests), so lines already yielded are skipped by index.
        """
        delivered = 0
        failures = 0
        ended_without_log = False
        while True:
            try:
                resp = self._call(lambda: self._open_log_stream(ref, version), retry=True)
                if on_open is not None:
                    on_open(_server_time(resp))
                # The read timeout set when the stream was opened stays on its socket for every later read.
                with contextlib.closing(resp):
                    for i, event in enumerate(self._events(resp)):
                        if i < delivered:
                            continue
                        text = str(event.get("data", "")).rstrip("\n")
                        t = event.get("time")
                        yield LogLine(
                            index=i,
                            stream=str(event.get("stream_name") or "stdout"),
                            text=redact(text),
                            time=float(t) if isinstance(t, int | float) else None,
                        )
                        delivered = i + 1
                        failures = 0
                return
            except _EmptyLogReply as exc:
                # A run cancelled while it was queued has no log, ever. An empty reply about a run that is still going
                # says nothing, so ask again; also once more after the end, in case the log was only just saved.
                if ended_without_log:
                    return
                ended_without_log = self.status(ref, version)[0] in TERMINAL_STATES
                error: Exception = exc
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                error = exc
            failures += 1
            if failures > max_failures:
                raise NetworkError(
                    "Lost the live log connection and could not restore it.",
                    "The job keeps running on Kaggle. Re-attach with `kgpu attach RUN`.",
                ) from error
            time.sleep(backoff_delay(failures))

    def log_so_far(self, ref: KernelRef, version: int, *, quiet_s: float = LOG_QUIET_S) -> Iterator[LogLine]:
        """What a running job has printed until now. Kaggle sends its log from the beginning and then goes on live,
        without a mark in between. But kgpu's own lines carry the time: the first one from after the question is the
        end. A job without such lines (it has only just begun, or hangs) ends when nothing comes for a while."""
        got: queue.Queue[LogLine | Exception | None] = queue.Queue()
        opened: list[float] = []

        def read() -> None:
            try:
                for line in self.stream_logs(ref, version, on_open=opened.append):
                    got.put(line)
                got.put(None)
            except Exception as exc:  # raised again below, where the caller sees it
                got.put(exc)

        # A read that waits for the next line cannot be interrupted: leave it behind, it ends with the command.
        threading.Thread(target=read, daemon=True).start()
        wait_s = max(quiet_s, LOG_BEGINS_S)
        while True:
            try:
                line = got.get(timeout=wait_s)
            except queue.Empty:
                return
            if line is None:
                return
            if isinstance(line, Exception):
                raise line
            yield line
            wait_s = quiet_s
            events = [event for text in line.text.split("\n") if (event := parse_event(text))]
            if any(isinstance(t := event.data.get("t"), int | float) and t >= opened[0] for event in events):
                return

    # -- outputs ----------------------------------------------------------------------------------------------

    def list_outputs(self, ref: KernelRef, version: int) -> list[str]:
        """File names (relative paths) of one version's saved outputs."""
        return [name for name, _url in self.list_output_urls(ref, version)]

    def list_output_urls(self, ref: KernelRef, version: int) -> list[tuple[str, str]]:
        """(file name, download URL) for every saved output. Follows all pages (500 per page)."""
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

        items: list[tuple[str, str]] = []
        token = ""
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug, req.version_label = ref.owner, ref.slug, f"v{version}"
            req.page_size = 500
            if token:
                req.page_token = token

            def page(req: Any = req) -> Any:
                return self._kernels.list_kernel_session_output(req)

            r = self._call(page, retry=True)
            items.extend((str(f.file_name), str(f.url)) for f in (r.files or []))
            token = r.next_page_token or ""
            if not token:
                return items

    def download_outputs_zip(self, session_id: int, dest: Path) -> Path:
        """Download all outputs of a session as one zip file (one request; far faster than file by file)."""
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiDownloadKernelOutputZipRequest,
        )

        req = ApiDownloadKernelOutputZipRequest()
        req.kernel_session_id = int(session_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + ".part")
        try:
            for attempt in range(RETRY_ATTEMPTS):
                resp = self._call(lambda: self._kernels.download_kernel_output_zip(req), retry=True)
                try:
                    with contextlib.closing(resp), partial.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
                except requests.RequestException:  # broken off in the middle: Kaggle cannot continue it, so begin again
                    time.sleep(backoff_delay(attempt))
                    continue
                replace_file(partial, dest)
                return dest
            raise NetworkError("The download broke off again and again.", "Check your internet connection.")
        finally:
            partial.unlink(missing_ok=True)

    @staticmethod
    def download_url(url: str, dest: Path) -> None:
        """Download one output file from the URL Kaggle listed for it. The URL carries its own access, so no
        Kaggle token is sent with it."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        for attempt in range(RETRY_ATTEMPTS):
            try:
                with requests.get(url, stream=True, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S)) as resp:
                    if resp.status_code == 200:
                        with partial.open("wb") as fh:
                            for chunk in resp.iter_content(chunk_size=1 << 20):
                                fh.write(chunk)
                        replace_file(partial, dest)
                        return
                    if resp.status_code < 500 and resp.status_code not in (408, 429):
                        raise KaggleRefusedError(
                            f"Kaggle refused the download of {dest.name} (HTTP {resp.status_code})."
                        )
            except requests.RequestException:  # no connection, or broken off in the middle
                partial.unlink(missing_ok=True)
            time.sleep(backoff_delay(attempt))
        raise NetworkError(f"Could not download {dest.name}.", "Check your internet connection, then run it again.")

    # -- what kgpu left in the account (kgpu clean) ---------------------------------------------------------

    def own_notebooks(self, prefix: str) -> list[OwnItem]:
        """This account's notebooks (private ones included) whose slug starts with `prefix`."""
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
        from kagglesdk.kernels.types.kernels_enums import KernelsListViewType

        items: list[OwnItem] = []
        page = 1
        while True:
            req = ApiListKernelsRequest()
            # no search term: Kaggle's search left out matching notebooks (seen 2026-12-19); filter here instead
            req.user, req.group = self.username, KernelsListViewType.PROFILE
            req.page, req.page_size = page, LIST_PAGE_SIZE

            def kernels_page(req: Any = req) -> Any:
                return self._kernels.list_kernels(req)

            found = self._call(kernels_page, retry=True).kernels or []
            for k in found:
                owner, _, slug = str(k.ref).partition("/")
                if owner == self.username and slug.startswith(prefix):
                    items.append(OwnItem("notebook", str(k.ref), _when(k.last_run_time), None))
            if len(found) < LIST_PAGE_SIZE:
                return items
            page += 1

    def own_datasets(self, prefix: str) -> list[OwnItem]:
        """This account's datasets (private ones included) whose slug starts with `prefix`."""
        from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetsRequest
        from kagglesdk.datasets.types.dataset_enums import DatasetSelectionGroup

        items: list[OwnItem] = []
        page = 1
        while True:
            req = ApiListDatasetsRequest()
            req.group, req.page, req.page_size = DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY, page, LIST_PAGE_SIZE

            def datasets_page(req: Any = req) -> Any:
                return self._datasets.list_datasets(req)

            found = self._call(datasets_page, retry=True).datasets or []
            for d in found:
                owner, _, slug = str(d.ref).partition("/")
                if owner == self.username and slug.startswith(prefix):
                    items.append(OwnItem("dataset", str(d.ref), _when(d.last_updated), d.total_bytes))
            if len(found) < LIST_PAGE_SIZE:
                return items
            page += 1

    def delete(self, item: OwnItem) -> None:
        """Delete a notebook (with all its versions and outputs) or a dataset. Cannot be undone."""
        owner, slug = item.ref.split("/", 1)
        if item.kind == "notebook":
            from kagglesdk.kernels.types.kernels_api_service import ApiDeleteKernelRequest

            kreq = ApiDeleteKernelRequest()
            kreq.user_name, kreq.kernel_slug = owner, slug
            error = self._call(lambda: self._kernels.delete_kernel(kreq), retry=False).error_message
        else:
            from kagglesdk.datasets.types.dataset_api_service import ApiDeleteDatasetRequest

            dreq = ApiDeleteDatasetRequest()
            dreq.owner_slug, dreq.dataset_slug = owner, slug
            error = self._call(lambda: self._datasets.delete_dataset(dreq), retry=False).error
        if error:
            raise KaggleRefusedError(f"Kaggle did not delete {item.ref}: {redact(str(error))}")

    # -- datasets ---------------------------------------------------------------------------------------------

    @property
    def _datasets(self) -> Any:
        return self._sdk.datasets.dataset_api_client

    def dataset_status(self, ref: str) -> str | None:
        """Processing state of a dataset's newest version (READY, ...), or None if there is no such dataset."""
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetStatusRequest

        req = ApiGetDatasetStatusRequest()
        req.owner_slug, req.dataset_slug = ref.split("/", 1)
        try:
            r = self._call(lambda: self._datasets.get_dataset_status(req), retry=True)
        except KaggleRefusedError as exc:
            if exc.status in (403, 404):
                return None  # a private dataset that does not exist answers 403 or 404
            raise
        return str(getattr(r.status, "name", r.status))

    def dataset_version(self, ref: str) -> int | None:
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

        req = ApiGetDatasetRequest()
        req.owner_slug, req.dataset_slug = ref.split("/", 1)
        r = self._call(lambda: self._datasets.get_dataset(req), retry=True)
        return int(r.current_version_number) if r.current_version_number else None

    def upload_blob(self, path: Path, on_bytes: Callable[[int], None] | None = None) -> str:
        """Upload one file for a dataset; returns the token that names it in a create request.

        Kaggle hands out a Google Cloud Storage resumable-upload URL (StartBlobUpload). The file goes there with a
        plain PUT and timeouts (the official uploader has none). After a failure the URL is asked how much arrived
        (PUT with `Content-Range: bytes */<size>`: 308 + Range header) and the upload resumes from there; a URL
        that expired (404) is replaced by a fresh one.
        """
        from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest

        size = path.stat().st_size
        req = ApiStartBlobUploadRequest()
        req.type = ApiBlobType.DATASET
        req.name = path.name
        req.content_length = size
        req.last_modified_epoch_seconds = int(path.stat().st_mtime)
        start = self._call(lambda: self._sdk.blobs.blob_api_client.start_blob_upload(req), retry=True)
        url, token = str(start.create_url), str(start.token)
        sent = 0
        for attempt in range(RETRY_ATTEMPTS):
            try:
                if attempt:
                    received = _bytes_received(url, size)
                    if received is None:  # the upload URL expired: start over with a new one
                        start = self._call(lambda: self._sdk.blobs.blob_api_client.start_blob_upload(req), retry=True)
                        url, token, received = str(start.create_url), str(start.token), 0
                    sent = received
                if sent >= size and attempt:
                    return token
                headers = {"Content-Range": f"bytes {sent}-{size - 1}/{size}"} if sent else {}
                with path.open("rb") as fh:
                    fh.seek(sent)
                    # requests treats a zero length as unknown and would switch to chunked encoding: send b""
                    body: Any = _ProgressReader(fh, size - sent, on_bytes) if size > sent else b""
                    resp = requests.put(url, data=body, headers=headers, timeout=(CONNECT_TIMEOUT_S, 300))
                if resp.status_code in (200, 201):
                    return token
                if resp.status_code < 500 and resp.status_code not in (308, 408, 429):
                    raise KaggleRefusedError(f"Kaggle's storage refused {path.name} (HTTP {resp.status_code}).")
            except (requests.ConnectionError, requests.Timeout):
                pass
            time.sleep(backoff_delay(attempt))
        raise NetworkError(f"Could not upload {path.name}.", "Check your internet connection, then run it again.")

    def create_dataset(self, ref: str, title: str, files: list[Any], notes: str) -> None:
        """Create a private dataset, or a new version when it exists, from uploaded files (ApiDatasetNewFile)."""
        from kagglesdk.datasets.types.dataset_api_service import (
            ApiCreateDatasetRequest,
            ApiCreateDatasetVersionRequest,
            ApiCreateDatasetVersionRequestBody,
        )

        owner, slug = ref.split("/", 1)
        if self.dataset_status(ref) is None:
            req = ApiCreateDatasetRequest()
            req.owner_slug, req.slug, req.title = owner, slug, title
            req.license_name = "unknown"
            req.is_private = True
            req.files = files
            r = self._call(lambda: self._datasets.create_dataset(req), retry=False)
        else:
            body = ApiCreateDatasetVersionRequestBody()
            body.version_notes = notes
            body.files = files
            vreq = ApiCreateDatasetVersionRequest()
            vreq.owner_slug, vreq.dataset_slug, vreq.body = owner, slug, body
            r = self._call(lambda: self._datasets.create_dataset_version(vreq), retry=False)
        if r.error:
            raise KaggleRefusedError(f"Kaggle did not accept dataset {ref}: {redact(r.error)}")


class _ProgressReader:
    """The rest of an open file as a request body: a known length (so requests sends Content-Length, which the
    storage requires, instead of chunked encoding) and a callback per chunk for progress."""

    def __init__(self, fh: Any, length: int, on_bytes: Callable[[int], None] | None) -> None:
        self._fh, self._length, self._on_bytes = fh, length, on_bytes

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[bytes]:
        while chunk := self._fh.read(1 << 20):
            if self._on_bytes:
                self._on_bytes(len(chunk))
            yield chunk


def _bytes_received(url: str, size: int) -> int | None:
    """How much of a resumable upload arrived: size if done, the Range header's end + 1, 0; None if expired."""
    resp = requests.put(url, headers={"Content-Length": "0", "Content-Range": f"bytes */{size}"}, timeout=60)
    if resp.status_code in (200, 201):
        return size
    if resp.status_code == 404:
        return None
    if resp.status_code == 308:
        ranges = resp.headers.get("Range", "")  # "bytes=0-1048575"
        return int(ranges.rsplit("-", 1)[1]) + 1 if "-" in ranges else 0
    raise NetworkError(f"Upload status check failed (HTTP {resp.status_code}).", "Run the command again.")
