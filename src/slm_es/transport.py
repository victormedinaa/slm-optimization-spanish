"""Plain HTTP over ``urllib``: the only module that touches the network.

Everything else receives these functions or ``JsonClient`` as injected
dependencies, so tests replace them without patching.
"""

import json
import urllib.request
from typing import Protocol

DOWNLOAD_TIMEOUT_SECONDS = 60.0
JsonObject = dict[str, object]


class JsonClient(Protocol):
    """Minimal JSON-over-HTTP client used by model runtimes."""

    def get(self, url: str) -> JsonObject:
        """Return the decoded JSON body of a GET request."""
        ...

    def post(self, url: str, payload: JsonObject) -> JsonObject:
        """Return the decoded JSON body of a POST with ``payload`` as JSON."""
        ...


class HttpResponseError(RuntimeError):
    """Raised when a server answers with something other than a JSON object."""


def fetch_bytes(url: str) -> bytes:
    """Download ``url`` and return its body; HTTP errors propagate."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        body: bytes = response.read()
    return body


class UrllibJsonClient:
    """``JsonClient`` backed by ``urllib`` with a per-request timeout in seconds."""

    def __init__(self, timeout_seconds: float) -> None:
        self._timeout = timeout_seconds

    def get(self, url: str) -> JsonObject:
        """Return the decoded JSON body of a GET request."""
        return self._send(urllib.request.Request(url))

    def post(self, url: str, payload: JsonObject) -> JsonObject:
        """Return the decoded JSON body of a POST with ``payload`` as JSON."""
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return self._send(request)

    def _send(self, request: urllib.request.Request) -> JsonObject:
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            decoded = json.loads(response.read().decode("utf-8"))
        if not isinstance(decoded, dict):
            raise HttpResponseError(f"{request.full_url} returned {type(decoded).__name__}")
        return decoded
