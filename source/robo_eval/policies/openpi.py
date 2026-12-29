"""Physical Intelligence openpi policy server (pi0, pi0-FAST, pi0.5): websocket + msgpack.

Speaks the protocol of `openpi_client.WebsocketClientPolicy` (packages/openpi-client in the
openpi repo): connect to ws://host:port, receive the server metadata as the first message, then
send one msgpack-encoded observation dict per query and receive {"actions": (T, D), ...}. Arrays
use openpi's msgpack_numpy encoding (b"__ndarray__", b"data", b"dtype", b"shape"). A text frame
from the server is an error message. Only `websockets` and `msgpack` are needed on the sim side.

What the observation dict looks like depends on the checkpoint's input transforms, so it's
configurable: `layout` picks a preset, `image_keys` / `state_keys` override it.

  layout="libero" (default; the shape openpi's LeRobot-format fine-tuning configs use):
      observation/image        third-person camera
      observation/wrist_image  wrist camera
      observation/state        all joints
      prompt
  layout="droid" (openpi's DroidInputs key names; official checkpoints expect a 7-joint Franka):
      observation/exterior_image_1_left, observation/wrist_image_left,
      observation/joint_position (arm joints), observation/gripper_position (gripper), prompt

Actions: `action_kind` joint_pos | joint_delta | joint_velocity, in `units` (native | sim).
Use joint_pos (the default) even for checkpoints trained with openpi's DeltaActions: the server's
AbsoluteActions output transform has already added the state back. joint_delta is only for datasets
whose raw actions are per-step deltas; rows accumulate and the gripper stays absolute. Velocities
are integrated with `velocity_dt` per row and must be physical (rad/s, or native units/s); DROID's
normalized [-1, 1] velocity commands are not, so official DROID checkpoints need scaling first. Extra action columns
(openpi pads to the model's action dim unless the output transform slices) are dropped.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from robo_eval.core import ActionChunk, ActionKind, ActionSpace, DeltaAnchor, EmbodimentSpec, Observation, Units

from .base import Policy

# --- openpi_client.msgpack_numpy, verbatim semantics -------------------------------------------


def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_pack_array)


def unpackb(data: bytes):
    import msgpack

    return msgpack.unpackb(data, object_hook=_unpack_array)


# --- image preprocessing, as openpi_client.image_tools.resize_with_pad ------------------------


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Aspect-preserving resize with zero padding (tf.image.resize_with_pad), bilinear, via PIL."""
    if img.shape[:2] == (height, width):
        return img
    from PIL import Image

    im = Image.fromarray(img)
    cur_w, cur_h = im.size
    ratio = max(cur_w / width, cur_h / height)
    rh, rw = int(cur_h / ratio), int(cur_w / ratio)
    im = im.resize((rw, rh), resample=Image.BILINEAR)
    canvas = Image.new(im.mode, (width, height), 0)
    canvas.paste(im, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(canvas)


# --- adapter ------------------------------------------------------------------------------------


def _preset(layout: str, embodiment: EmbodimentSpec) -> tuple[dict[str, str], dict[str, list[int]]]:
    third = [c.name for c in embodiment.cameras_with_role("third_person")]
    wrist = [c.name for c in embodiment.cameras_with_role("wrist")]
    arm, grip = embodiment.arm_indices, embodiment.gripper_indices
    if layout == "libero":
        images = {}
        if third:
            images[third[0]] = "observation/image"
        if wrist:
            images[wrist[0]] = "observation/wrist_image"
        return images, {"observation/state": list(range(embodiment.num_joints))}
    if layout == "droid":
        images = {}
        if third:
            images[third[0]] = "observation/exterior_image_1_left"
        if wrist:
            images[wrist[0]] = "observation/wrist_image_left"
        return images, {"observation/joint_position": arm, "observation/gripper_position": grip}
    raise ValueError(f"unknown openpi layout {layout!r} (libero | droid, or pass image_keys/state_keys)")


class OpenPiPolicy(Policy):
    """
    host / port / api_key: the openpi policy server (`scripts/serve_policy.py`, default port 8000).
    layout, image_keys ({camera: key}), state_keys ({key: joint indices}), prompt_key: request layout.
    image_size: (H, W) the images are resized-with-pad to on the client, as openpi's examples do
        (None = send as rendered).
    state_units: units of the state sent (native, i.e. what the training data stored, or sim).
    action_kind / units / absolute_joints / velocity_dt: how to read the returned actions.
    connect_timeout_s / timeout_s: websocket open / per-query receive timeouts.
    first_timeout_s: timeout for the first query, which JIT-compiles the model on the server.

    A timeout, server error or lost connection closes the socket and raises TimeoutError or
    ConnectionError, which stops an eval run instead of scoring the remaining episodes as failures.
    """

    name = "openpi"
    default_action_horizon = 8  # openpi examples replan every 5-10 steps of a 10-50 step chunk

    def __init__(
        self,
        embodiment: EmbodimentSpec,
        host: str = "localhost",
        port: int = 8000,
        api_key: str | None = None,
        layout: str = "libero",
        image_keys: Mapping[str, str] | None = None,
        state_keys: Mapping[str, list[int]] | None = None,
        prompt_key: str = "prompt",
        image_size: tuple[int, int] | None = (224, 224),
        state_units: str = "native",
        action_kind: str = "joint_pos",
        units: str = "native",
        absolute_joints: list[int] | None = None,
        velocity_dt: float | None = None,
        connect_timeout_s: float = 30.0,
        timeout_s: float = 30.0,
        first_timeout_s: float = 300.0,
        conn: Any = None,
    ):
        super().__init__(embodiment)
        preset_images, preset_state = _preset(layout, embodiment)
        self.image_keys = dict(image_keys) if image_keys is not None else preset_images
        self.state_keys = {k: list(v) for k, v in (state_keys or preset_state).items()}
        self.prompt_key = prompt_key
        self.image_size = tuple(image_size) if image_size else None
        self.state_units = Units(state_units)
        if action_kind not in ("joint_pos", "joint_delta", "joint_velocity"):
            raise ValueError(f"action_kind must be joint_pos, joint_delta or joint_velocity, got {action_kind!r}")
        if action_kind == "joint_velocity" and not velocity_dt:
            raise ValueError("action_kind=joint_velocity needs velocity_dt (seconds per action row)")
        self.action_kind, self.units, self.velocity_dt = action_kind, Units(units), velocity_dt
        self.absolute_joints = tuple(absolute_joints if absolute_joints is not None else embodiment.gripper_indices)
        self.host, self.port, self.api_key = host, port, api_key
        self.connect_timeout_s, self.timeout_s = connect_timeout_s, timeout_s
        self.first_timeout_s = first_timeout_s
        self._answered = False
        self._conn = conn
        self.server_metadata: dict = {}

    # -- connection --------------------------------------------------------------------------
    @property
    def uri(self) -> str:
        return self.host if self.host.startswith(("ws://", "wss://")) else f"ws://{self.host}:{self.port}"

    def connect(self) -> None:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect

        self.close()
        headers = {"Authorization": f"Api-Key {self.api_key}"} if self.api_key else None
        try:
            # entered as a context manager (closed in close()), as newer websockets versions expect
            self._conn = connect(self.uri, compression=None, max_size=None, additional_headers=headers,
                                 open_timeout=self.connect_timeout_s).__enter__()
        except (OSError, WebSocketException) as e:  # OSError includes TimeoutError
            raise ConnectionError(f"cannot connect to the openpi server at {self.uri}: {e}") from e
        self._answered = False
        self.server_metadata = unpackb(self._exchange(None, self.connect_timeout_s)) or {}

    def _exchange(self, data: bytes | None, timeout_s: float) -> bytes:
        """Send `data` (if any) and return the server's next message.

        Any failure closes the connection. After a timeout the late reply would otherwise be read
        as the answer to the next query, and the openpi server closes after reporting an error.
        """
        from websockets.exceptions import WebSocketException

        if self._conn is None:
            raise ConnectionError("OpenPiPolicy is not connected; call connect() first")
        try:
            if data is not None:
                self._conn.send(data)
            message = self._conn.recv(timeout=timeout_s)
        except TimeoutError as e:
            self.close()
            raise TimeoutError(f"openpi server did not answer within {timeout_s} s") from e
        except (OSError, WebSocketException) as e:
            self.close()
            raise ConnectionError(f"lost the connection to the openpi server: {e}") from e
        except BaseException:  # e.g. Ctrl-C between send and recv
            self.close()
            raise
        if isinstance(message, str):  # the server sends its traceback as text, then closes
            self.close()
            raise ConnectionError(f"openpi server error:\n{message}")
        return message

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    # -- inference ---------------------------------------------------------------------------
    def build_request(self, obs: Observation) -> dict:
        missing = [c for c in self.image_keys if c not in obs.images]
        if missing:
            raise KeyError(f"observation has no image for cameras {missing} (has {sorted(obs.images)})")
        state = self.embodiment.to_native(obs.joint_pos) if self.state_units == Units.NATIVE else obs.joint_pos
        request: dict[str, Any] = {}
        for cam, key in self.image_keys.items():
            img = obs.images[cam]
            request[key] = resize_with_pad(img, *self.image_size) if self.image_size else img
        for key, idx in self.state_keys.items():
            request[key] = np.asarray(state[idx], dtype=np.float32)
        request[self.prompt_key] = self.instruction
        return request

    def parse_response(self, response: Mapping[str, Any]) -> ActionChunk:
        if "actions" not in response:
            raise KeyError(f"openpi response has no 'actions' (keys: {sorted(response)})")
        a = np.asarray(response["actions"], dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        j = self.embodiment.num_joints
        if a.ndim != 2 or a.shape[1] < j:
            raise ValueError(f"openpi actions must be (T, >= {j}), got {a.shape}")
        a = a[:, :j]
        if self.action_kind == "joint_pos":
            return ActionChunk(a, ActionSpace(ActionKind.JOINT_POS, self.units))
        if self.action_kind == "joint_delta":
            return ActionChunk(a, ActionSpace(ActionKind.JOINT_DELTA, self.units, DeltaAnchor.CUMULATIVE,
                                              absolute_joints=self.absolute_joints))
        # joint_velocity: per-row velocity * dt, integrated row by row; absolute joints pass through
        d = a.copy()
        moving = [i for i in range(j) if i not in self.absolute_joints]
        d[:, moving] *= self.velocity_dt
        return ActionChunk(d, ActionSpace(ActionKind.JOINT_DELTA, self.units, DeltaAnchor.CUMULATIVE,
                                          absolute_joints=self.absolute_joints))

    def infer(self, obs: Observation) -> ActionChunk:
        timeout_s = self.timeout_s if self._answered else max(self.timeout_s, self.first_timeout_s)
        response = self._exchange(packb(self.build_request(obs)), timeout_s)
        self._answered = True
        return self.parse_response(unpackb(response))

    def describe(self) -> dict:
        return {"policy": self.name, "server": self.uri, "image_keys": self.image_keys,
                "state_keys": self.state_keys, "action_kind": self.action_kind, "units": self.units.value,
                "server_metadata": {k: v for k, v in self.server_metadata.items() if isinstance(v, (str, int, float, bool))}}
