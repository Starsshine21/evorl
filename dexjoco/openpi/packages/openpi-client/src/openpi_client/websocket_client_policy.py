import logging
import os
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                logging.info(f"Connecting websocket to {self._uri}")
                _append_ws_debug(f"WAIT connect {self._uri}")
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers
                )
                logging.info(f"Connected websocket to {self._uri}, waiting for metadata")
                _append_ws_debug(f"CONNECTED {self._uri} waiting_metadata")
                metadata = msgpack_numpy.unpackb(conn.recv())
                logging.info(f"Received metadata keys: {list(metadata.keys()) if isinstance(metadata, dict) else type(metadata)}")
                _append_ws_debug(
                    f"METADATA {list(metadata.keys()) if isinstance(metadata, dict) else type(metadata)}"
                )
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                _append_ws_debug("CONN_REFUSED")
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        logging.info(f"Sending obs keys: {list(obs.keys())}")
        _append_ws_debug(f"SEND keys={list(obs.keys())}")
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        logging.info(f"Received response type: {type(response)}")
        _append_ws_debug(f"RECV type={type(response)}")
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            _append_ws_debug(f"RECV_STR {response[:500]}")
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass


def _append_ws_debug(message: str) -> None:
    path = os.environ.get("OPENPI_CLIENT_DEBUG_LOG")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as file:
            file.write(message + "\n")
    except OSError:
        pass
