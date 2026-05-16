"""Translation layer between httpx's public API and the pyreqwest engine.

httpx is a thin facade. All of the sensitive and difficult parts -- network
I/O, TLS, HTTP/1.1 and HTTP/2, connection pooling, redirect following and the
cookie store -- are handled by pyreqwest (a Python binding to Rust's reqwest).
httpx keeps ownership of URL handling, header/parameter merging, request body
encoding, response decoding and the public model objects.
"""
import re
import ssl
import typing
from contextlib import AsyncExitStack, ExitStack
from datetime import timedelta
from pathlib import Path

from pyreqwest.client import Client as PyAsyncClient
from pyreqwest.client import ClientBuilder
from pyreqwest.client import SyncClient as PySyncClient
from pyreqwest.client import SyncClientBuilder
from pyreqwest.exceptions import (
    BuilderError,
    ConnectTimeoutError,
    DecodeError,
    PoolTimeoutError,
    PyreqwestError,
    ReadTimeoutError,
    RedirectError,
    RequestTimeoutError,
    WriteTimeoutError,
)
from pyreqwest.exceptions import ConnectError as PyConnectError
from pyreqwest.exceptions import NetworkError as PyNetworkError
from pyreqwest.exceptions import ReadError as PyReadError
from pyreqwest.exceptions import WriteError as PyWriteError
from pyreqwest.proxy import ProxyBuilder

from ._config import Limits, Proxy
from ._exceptions import (
    ConnectError,
    ConnectTimeout,
    DecodingError,
    InvalidURL,
    NetworkError,
    PoolTimeout,
    ReadError,
    ReadTimeout,
    RequestNotRead,
    TimeoutException,
    TooManyRedirects,
    TransportError,
    WriteError,
    WriteTimeout,
)
from ._models import Request, Response
from ._types import AsyncByteStream, SyncByteStream

__all__ = ["build_sync_client", "build_async_client", "send_sync", "send_async"]


# pyreqwest exception -> httpx exception, ordered most-specific first.
_EXCEPTION_MAPPING: typing.List[typing.Tuple[type, type]] = [
    (ConnectTimeoutError, ConnectTimeout),
    (ReadTimeoutError, ReadTimeout),
    (WriteTimeoutError, WriteTimeout),
    (PoolTimeoutError, PoolTimeout),
    (RequestTimeoutError, TimeoutException),
    (PyConnectError, ConnectError),
    (PyReadError, ReadError),
    (PyWriteError, WriteError),
    (PyNetworkError, NetworkError),
    (RedirectError, TooManyRedirects),
    (DecodeError, DecodingError),
]

_PEM_CERTIFICATE = re.compile(
    rb"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", re.DOTALL
)


def map_exception(exc: PyreqwestError, request: Request) -> Exception:
    """Translate a pyreqwest error into the matching httpx exception."""
    message = getattr(exc, "message", None) or str(exc)
    for pyreqwest_cls, httpx_cls in _EXCEPTION_MAPPING:
        if isinstance(exc, pyreqwest_cls):
            return httpx_cls(message, request=request)
    if isinstance(exc, BuilderError):
        return InvalidURL(message)
    return TransportError(message, request=request)


def _proxy_builder(kind: str, value: typing.Union[Proxy, str]) -> ProxyBuilder:
    factory = {
        "all": ProxyBuilder.all,
        "http": ProxyBuilder.http,
        "https": ProxyBuilder.https,
    }[kind]
    if isinstance(value, Proxy):
        builder = factory(str(value.url))
        if value.auth is not None:
            builder = builder.basic_auth(value.auth[0], value.auth[1])
        if value.headers:
            builder = builder.headers(value.headers.multi_items())
        return builder
    return factory(str(value))


def _apply_proxies(
    builder: typing.Any, proxies: typing.Any, trust_env: bool
) -> typing.Any:
    if proxies is None:
        # When trust_env is set, reqwest itself honors the HTTP_PROXY,
        # HTTPS_PROXY and NO_PROXY environment variables.
        if not trust_env:
            builder = builder.no_proxy()
        return builder

    if isinstance(proxies, dict):
        for key, value in proxies.items():
            if value is None:
                continue
            normalized = str(key).rstrip("/:")
            if normalized in ("all", ""):
                kind = "all"
            elif normalized == "http":
                kind = "http"
            elif normalized == "https":
                kind = "https"
            else:
                raise ValueError(
                    "The pyreqwest-backed httpx only supports 'all://', 'http://' "
                    f"and 'https://' proxy keys, not {key!r}."
                )
            builder = builder.proxy(_proxy_builder(kind, value))
        return builder

    return builder.proxy(_proxy_builder("all", proxies))


def _configure_builder(
    builder: typing.Any,
    *,
    verify: typing.Any,
    cert: typing.Any,
    http1: bool,
    http2: bool,
    proxies: typing.Any,
    limits: Limits,
    follow_redirects: bool,
    max_redirects: int,
    trust_env: bool,
) -> typing.Any:
    builder = builder.follow_redirects(bool(follow_redirects))
    builder = builder.max_redirects(int(max_redirects))
    builder = builder.default_cookie_store(True)
    # Response decompression is left to httpx's own decoders so that
    # `response.iter_raw()` keeps returning the untouched payload.
    builder = builder.gzip(False).brotli(False).zstd(False).deflate(False)

    if http2 and not http1:
        builder = builder.http2_prior_knowledge()
    elif http2:
        builder = builder.http2(True)

    if verify is False:
        builder = builder.danger_accept_invalid_certs(True)
    elif verify is True:
        pass
    elif isinstance(verify, ssl.SSLContext):
        raise TypeError(
            "The pyreqwest-backed httpx does not support passing an "
            "ssl.SSLContext as `verify`. Use True, False, or a CA bundle path."
        )
    else:
        bundle = Path(verify).read_bytes()
        for certificate in _PEM_CERTIFICATE.findall(bundle) or [bundle]:
            builder = builder.add_root_certificate_pem(certificate)

    if cert is not None:
        if isinstance(cert, str):
            identity = Path(cert).read_bytes()
        elif isinstance(cert, (tuple, list)) and len(cert) == 2 and cert[1]:
            identity = Path(cert[0]).read_bytes() + b"\n" + Path(cert[1]).read_bytes()
        else:
            raise TypeError(
                "The pyreqwest-backed httpx supports `cert` as a PEM file path "
                "or a (certfile, keyfile) tuple of PEM paths only."
            )
        builder = builder.identity_pem(identity)

    builder = _apply_proxies(builder, proxies, trust_env)

    if limits.max_connections is not None:
        builder = builder.max_connections(limits.max_connections)
    if limits.max_keepalive_connections is not None:
        builder = builder.pool_max_idle_per_host(limits.max_keepalive_connections)
    if limits.keepalive_expiry is not None:
        builder = builder.pool_idle_timeout(
            timedelta(seconds=limits.keepalive_expiry)
        )

    # Timeouts are applied per request from `request.extensions["timeout"]`,
    # since httpx allows overriding the timeout on a per-request basis.
    return builder


def build_sync_client(**config: typing.Any) -> PySyncClient:
    return _configure_builder(SyncClientBuilder(), **config).build()


def build_async_client(**config: typing.Any) -> PyAsyncClient:
    return _configure_builder(ClientBuilder(), **config).build()


def _prepare_builder(pyclient: typing.Any, request: Request) -> typing.Any:
    builder = pyclient.request(request.method, str(request.url))
    builder = builder.headers(request.headers.multi_items())

    try:
        content = request.content
    except RequestNotRead:
        builder = builder.body_stream(request.stream)
    else:
        if content:
            builder = builder.body_bytes(content)

    timeout = request.extensions.get("timeout")
    if isinstance(timeout, dict):
        total = sum(value for value in timeout.values() if value is not None)
        if total > 0:
            builder = builder.timeout(timedelta(seconds=total))

    return builder


def _build_response(
    pyresp: typing.Any,
    request: Request,
    stream: typing.Union[SyncByteStream, AsyncByteStream],
    default_encoding: typing.Union[str, typing.Callable[[bytes], str]],
) -> Response:
    return Response(
        status_code=pyresp.status,
        headers=list(pyresp.headers.items()),
        stream=stream,
        request=request,
        extensions={
            "http_version": pyresp.version.encode("ascii", "ignore"),
            "pyreqwest_response": pyresp,
        },
        default_encoding=default_encoding,
    )


def send_sync(
    pyclient: PySyncClient,
    request: Request,
    default_encoding: typing.Union[str, typing.Callable[[bytes], str]],
) -> Response:
    builder = _prepare_builder(pyclient, request)
    exit_stack = ExitStack()
    try:
        pyresp = exit_stack.enter_context(builder.build_streamed())
    except PyreqwestError as exc:
        exit_stack.close()
        raise map_exception(exc, request) from exc
    except BaseException:
        exit_stack.close()
        raise
    stream = SyncResponseStream(pyresp, exit_stack, request)
    return _build_response(pyresp, request, stream, default_encoding)


async def send_async(
    pyclient: PyAsyncClient,
    request: Request,
    default_encoding: typing.Union[str, typing.Callable[[bytes], str]],
) -> Response:
    builder = _prepare_builder(pyclient, request)
    exit_stack = AsyncExitStack()
    try:
        pyresp = await exit_stack.enter_async_context(builder.build_streamed())
    except PyreqwestError as exc:
        await exit_stack.aclose()
        raise map_exception(exc, request) from exc
    except BaseException:
        await exit_stack.aclose()
        raise
    stream = AsyncResponseStream(pyresp, exit_stack, request)
    return _build_response(pyresp, request, stream, default_encoding)


class SyncResponseStream(SyncByteStream):
    """Adapts a pyreqwest streaming body reader to httpx's SyncByteStream."""

    def __init__(
        self, pyresp: typing.Any, exit_stack: ExitStack, request: Request
    ) -> None:
        self._reader = pyresp.body_reader
        self._exit_stack = exit_stack
        self._request = request

    def __iter__(self) -> typing.Iterator[bytes]:
        while True:
            try:
                chunk = self._reader.read()
            except PyreqwestError as exc:
                raise map_exception(exc, self._request) from exc
            if chunk is None:
                return
            yield bytes(chunk)

    def close(self) -> None:
        try:
            self._exit_stack.close()
        except PyreqwestError:
            pass


class AsyncResponseStream(AsyncByteStream):
    """Adapts a pyreqwest streaming body reader to httpx's AsyncByteStream."""

    def __init__(
        self, pyresp: typing.Any, exit_stack: AsyncExitStack, request: Request
    ) -> None:
        self._reader = pyresp.body_reader
        self._exit_stack = exit_stack
        self._request = request

    async def __aiter__(self) -> typing.AsyncIterator[bytes]:
        while True:
            try:
                chunk = await self._reader.read()
            except PyreqwestError as exc:
                raise map_exception(exc, self._request) from exc
            if chunk is None:
                return
            yield bytes(chunk)

    async def aclose(self) -> None:
        try:
            await self._exit_stack.aclose()
        except PyreqwestError:
            pass
