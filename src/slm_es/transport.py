"""Plain HTTP over ``urllib``: the only module that touches the network.

Everything else receives these functions as injected dependencies, so
tests replace them without patching.
"""

import urllib.request

DOWNLOAD_TIMEOUT_SECONDS = 60.0


def fetch_bytes(url: str) -> bytes:
    """Download ``url`` and return its body; HTTP errors propagate."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        body: bytes = response.read()
    return body
