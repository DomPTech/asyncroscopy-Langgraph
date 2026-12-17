"""Read the raw counts of an acquisition from asyncroscopy's Tiled data server."""

import json
import os
from typing import Any
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import numpy as np

from ..core.roles import ScopeError
from ..settings import is_loopback

JSON = "application/json"
BYTES = "application/octet-stream"


class TiledData:
    """The arrays that one Tiled server keeps, each under the key that an acquisition tool returned."""

    def __init__(self, address: str, timeout: float = 60.0) -> None:
        """Read from the Tiled server at address."""
        self.address, self.timeout = address.rstrip("/"), timeout

    def read(self, key: str) -> tuple[np.ndarray, dict[str, Any]]:
        """The array saved under key, and the facts saved with it, such as its pixel size."""
        try:
            path, node = self._find_array(quote(key))
            raw = self.fetch(f"array/full/{path}?format={BYTES}", BYTES)
            array = np.frombuffer(raw, self._dtype(node["structure"]["data_type"]))
            return array.reshape(node["structure"]["shape"]), node["metadata"]
        except (OSError, ValueError, LookupError, TypeError) as problem:
            raise ScopeError(
                f"the data was saved as {key}, but Tiled at {self.address} did not give it: {problem}"
            ) from problem

    def _find_array(self, path: str) -> tuple[str, dict[str, Any]]:
        """Go down from path to an array: the primary one when the file names it, else the first one."""
        node = self._json(f"metadata/{path}")["data"]["attributes"]
        primary = node["metadata"].get("primary_array")
        if primary:
            path = f"{path}/{quote(primary)}"
            node = self._json(f"metadata/{path}")["data"]["attributes"]
        while node["structure_family"] == "container":
            first = self._json(f"search/{path}")["data"][0]
            path, node = f"{path}/{quote(first['id'])}", first["attributes"]
        return path, node

    @staticmethod
    def _dtype(kind: dict[str, Any]) -> str:
        """The numpy dtype of a Tiled data_type."""
        order = ">" if kind["endianness"] == "big" else "<"
        return f"{order}{kind['kind']}{kind['itemsize']}"

    def _json(self, path: str) -> dict[str, Any]:
        """The JSON at path."""
        return json.loads(self.fetch(path, JSON))

    def fetch(self, path: str, kind: str) -> bytes:
        """The bytes at path under /api/v1, of the media type kind."""
        headers = {"Accept": kind}
        secret = self._secret()
        if secret:
            headers["Authorization"] = f"Apikey {secret}"
        with urlopen(
            Request(f"{self.address}/api/v1/{path}", headers=headers), timeout=self.timeout
        ) as reply:
            return reply.read()

    def _secret(self) -> str:
        """The API key from the environment. A Tiled server on this computer uses "secret" unless the environment says otherwise."""
        usual = "secret" if is_loopback(urlsplit(self.address).hostname) else ""
        return os.environ.get("ASYNCROSCOPY_TILED_API_KEY", usual)
