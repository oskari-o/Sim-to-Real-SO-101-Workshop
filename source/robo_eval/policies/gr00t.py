"""NVIDIA GR00T N1.6+ policy server (Isaac-GR00T `PolicyServer`, ZMQ + msgpack).

The request is the nested video / state / language format with (batch, time) dims that the
workshop uses (N1.6). N1.5 servers expect flat `state.*` / `video.*` keys and need another adapter.

Generic over embodiments: the state/action groups come from the embodiment's
`aliases["gr00t"]` (e.g. SO-101: single_arm = joints 0-4, gripper = joint 5), so the same adapter
serves any embodiment a GR00T checkpoint was fine-tuned for. Values go over the wire in the
embodiment's native units, as in the LeRobot datasets GR00T is fine-tuned on.

Ported from the workshop's GR00TRemotePolicy (sim_to_real_so101/utils/lerobot_interface.py), which
stays as is for the workshop's lerobot_eval.py. The wire format is the workshop's (MsgSerializer:
msgpack with numpy arrays as .npy bytes); the socket handling is our own, because the workshop's
PolicyClient never applies its timeout (a hung server blocks forever) and leaks the old socket on
reconnect, which then hangs interpreter shutdown in zmq's context.term().
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from robo_eval.core import ActionChunk, EmbodimentSpec, Observation
from robo_eval.core.spaces import JOINT_POS_NATIVE

from .base import Policy

LANGUAGE_KEY = "annotation.human.task_description"


def _add_batch_time_dims(obs: dict) -> dict:
    """Same as the workshop: arrays get (1, 1, ...) leading dims, other leaves become [[x]]."""

    def add(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                out[k] = v[np.newaxis, np.newaxis, ...]
            elif isinstance(v, dict):
                out[k] = add(v)
            else:
                out[k] = [[v]]
        return out

    return add(obs)


class Gr00tPolicy(Policy):
    """
    host / port / api_token: the GR00T policy server.
    camera_map: {sim camera name: model video key}. Cameras not in the map are not sent. Default:
        every embodiment camera under its own name.
    timeout_ms: receive timeout; a hung server raises TimeoutError instead of blocking forever.
    client: inject a client object with get_action/reset/ping (tests).
    """

    name = "gr00t"
    default_action_horizon = 16  # the workshop's lerobot_eval.py default

    def __init__(
        self,
        embodiment: EmbodimentSpec,
        host: str = "localhost",
        port: int = 5555,
        api_token: str | None = None,
        camera_map: Mapping[str, str] | None = None,
        timeout_ms: int = 15000,
        client: Any = None,
    ):
        super().__init__(embodiment)
        cfg = embodiment.aliases.get("gr00t")
        if not cfg or "state_groups" not in cfg:
            raise ValueError(f"embodiment {embodiment.name!r} has no aliases['gr00t']['state_groups']")
        self.state_groups = {k: list(v) for k, v in cfg["state_groups"].items()}
        self.action_groups = {k: list(v) for k, v in cfg.get("action_groups", cfg["state_groups"]).items()}
        covered = sorted(i for idx in self.action_groups.values() for i in idx)
        if covered != list(range(embodiment.num_joints)):
            raise ValueError(f"gr00t action groups must cover each joint once, got {self.action_groups}")
        self.camera_map = dict(camera_map) if camera_map else {c.name: c.name for c in embodiment.cameras}
        self.host, self.port, self.api_token, self.timeout_ms = host, port, api_token, timeout_ms
        self._client = client

    # -- connection --------------------------------------------------------------------------
    def connect(self) -> None:
        if self._client is None:
            self._client = Gr00tZmqClient(self.host, self.port, self.api_token, self.timeout_ms)
        if not self._client.ping():
            raise ConnectionError(f"GR00T policy server not reachable at {self.host}:{self.port}")

    def _require_client(self):
        if self._client is None:
            raise RuntimeError("Gr00tPolicy is not connected; call connect() first")
        return self._client

    def reset(self, instruction: str) -> None:
        super().reset(instruction)
        self._require_client().reset()

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None

    # -- inference ---------------------------------------------------------------------------
    def build_request(self, obs: Observation) -> dict:
        native = self.embodiment.to_native(obs.joint_pos).astype(np.float32)
        missing = [n for n in self.camera_map if n not in obs.images]
        if missing:
            raise KeyError(f"observation has no image for cameras {missing} (has {sorted(obs.images)})")
        return _add_batch_time_dims(
            {
                "video": {key: obs.images[name] for name, key in self.camera_map.items()},
                "state": {g: native[idx] for g, idx in self.state_groups.items()},
                "language": {LANGUAGE_KEY: self.instruction},
            }
        )

    def parse_response(self, action: Mapping[str, Any]) -> ActionChunk:
        missing = [g for g in self.action_groups if g not in action]
        if missing:
            raise KeyError(f"GR00T response lacks action groups {missing} (got {sorted(action)})")
        arrays = {g: np.asarray(action[g], dtype=np.float64) for g in self.action_groups}
        for g, a in arrays.items():
            if a.ndim != 3 or a.shape[0] != 1 or a.shape[2] != len(self.action_groups[g]):
                raise ValueError(f"action group {g!r} must be (1, T, {len(self.action_groups[g])}), got {a.shape}")
        horizons = {a.shape[1] for a in arrays.values()}
        if len(horizons) != 1:
            raise ValueError(f"action groups have different horizons: { {g: a.shape for g, a in arrays.items()} }")
        out = np.zeros((horizons.pop(), self.embodiment.num_joints))
        for g, idx in self.action_groups.items():
            out[:, idx] = arrays[g][0].reshape(out.shape[0], len(idx))
        return ActionChunk(out, JOINT_POS_NATIVE)

    def infer(self, obs: Observation) -> ActionChunk:
        action, _info = self._require_client().get_action(self.build_request(obs))
        return self.parse_response(action)

    def describe(self) -> dict:
        return {"policy": self.name, "server": f"{self.host}:{self.port}", "cameras": self.camera_map}


class Gr00tZmqClient:
    """REQ client for the Isaac-GR00T PolicyServer with a receive timeout and clean reconnects.

    One client per thread (zmq sockets aren't thread-safe). If anything interrupts a call between
    send and receive (timeout, Ctrl-C, a decode error), the REQ socket is recreated, so a late
    reply can't be mistaken for the answer to the next request and the client stays usable.
    """

    def __init__(self, host: str, port: int, api_token: str | None = None, timeout_ms: int = 15000):
        import zmq

        self.host, self.port, self.api_token, self.timeout_ms = host, port, api_token, timeout_ms
        self._zmq = zmq
        self._ctx = zmq.Context.instance()
        self._sock = None
        self._open()

    def _open(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
        self._sock = self._ctx.socket(self._zmq.REQ)
        self._sock.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
        self._sock.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
        self._sock.setsockopt(self._zmq.LINGER, 0)
        self._sock.connect(f"tcp://{self.host}:{self.port}")

    def call(self, endpoint: str, data: dict | None = None, requires_input: bool = True):
        from sim_to_real_so101.gr00t_client.server_client import MsgSerializer

        request: dict = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token
        try:
            self._sock.send(MsgSerializer.to_bytes(request))
            message = self._sock.recv()
            response = None if message == b"ERROR" else MsgSerializer.from_bytes(message)
        except self._zmq.Again as e:
            self._open()  # a REQ socket that missed its reply can't send again
            raise TimeoutError(f"GR00T server at {self.host}:{self.port} did not answer within {self.timeout_ms} ms") from e
        except BaseException:
            self._open()
            raise
        if message == b"ERROR":
            raise RuntimeError("GR00T server error; is the right policy server running?")
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T server error: {response['error']}")
        return response

    def ping(self) -> bool:
        """True if the server answers. Server-side errors (e.g. a wrong API token) are raised."""
        try:
            self.call("ping", requires_input=False)
            return True
        except TimeoutError:
            return False

    def reset(self, options=None):
        return self.call("reset", {"options": options})

    def get_action(self, observation: dict, options=None):
        action, info = self.call("get_action", {"observation": observation, "options": options})
        return action, info

    def kill_server(self) -> None:
        self.call("kill", requires_input=False)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
