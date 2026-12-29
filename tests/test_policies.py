import numpy as np
import pytest

from robo_eval.core import ActionChunk, ActionKind, ActionSpace, Observation, Units
from robo_eval.embodiments import get_embodiment, so101
from robo_eval.policies import PolicyRunner, make_policy, policy_class
from robo_eval.policies.base import Policy

SO101 = get_embodiment("so101")
HOME = np.array(so101.HOME_RAD)


def _obs(q=HOME, step=0):
    imgs = {c.name: np.full((c.height, c.width, 3), 7, np.uint8) for c in SO101.cameras}
    return Observation(joint_pos=q, images=imgs, instruction="do it", step=step)


class CountingPolicy(Policy):
    name = "counting"

    def __init__(self, embodiment, T=4):
        super().__init__(embodiment)
        self.T, self.calls = T, 0

    def infer(self, obs):
        self.calls += 1
        rows = obs.joint_pos[None, :] + np.arange(1, self.T + 1)[:, None] * 0.01
        return ActionChunk(rows, ActionSpace())


def test_registry_lookup():
    assert policy_class("hold").name == "hold"
    from robo_eval.policies.baselines import HomePolicy

    assert policy_class("robo_eval.policies.baselines:HomePolicy") is HomePolicy
    with pytest.raises(KeyError, match="known"):
        policy_class("nope")


@pytest.mark.parametrize("horizon,queries", [(0, 2), (2, 4), (1, 8), (10, 2)])
def test_runner_requeries_per_horizon(horizon, queries):
    pol = CountingPolicy(SO101, T=4)
    runner = PolicyRunner(pol, action_horizon=horizon)
    runner.reset("x")
    for t in range(8):
        target = runner.step(_obs())
        assert target.shape == (6,)
    assert pol.calls == queries == runner.num_queries
    runner.reset("y")
    assert runner.num_queries == 0 and pol.instruction == "y"


def test_hold_and_home():
    q = HOME + 0.1
    assert np.allclose(PolicyRunner(make_policy("hold", SO101)).step(_obs(q)), q)
    assert np.allclose(PolicyRunner(make_policy("home", SO101)).step(_obs(q)), HOME)


def test_replay_native_positions_then_hold():
    native = SO101.to_native(np.stack([HOME, HOME + 0.1]))
    runner = PolicyRunner(make_policy("replay", SO101, actions=native))
    runner.reset("x")
    out = [runner.step(_obs(HOME + 5.0)) for _ in range(4)]  # measured state is ignored for positions
    np.testing.assert_allclose(out[0], HOME)
    np.testing.assert_allclose(out[1], HOME + 0.1)
    np.testing.assert_allclose(out[3], HOME + 0.1)


def test_replay_deltas_integrate_from_first_state(tmp_path):
    path = tmp_path / "demo.npz"
    np.savez(path, actions=np.full((3, 6), 0.1), units="sim", kind="joint_delta")
    runner = PolicyRunner(make_policy("replay", SO101, path=str(path)))
    runner.reset("x")
    out = [runner.step(_obs(HOME + 9.0 if t else HOME)) for t in range(3)]  # later states drift
    np.testing.assert_allclose(out[2], HOME + 0.3)  # follows its own path, not the measured state


def test_replay_reads_bytes_metadata(tmp_path):
    path = tmp_path / "demo.npz"
    np.savez(path, actions=np.zeros((2, 6)), units=np.bytes_(b"sim"), kind=np.bytes_(b"joint_delta"))
    pol = make_policy("replay", SO101, path=str(path))
    assert pol.units.value == "sim" and pol.kind.value == "joint_delta"


def test_runner_default_horizon_and_converter():
    pol = CountingPolicy(SO101, T=4)
    pol.default_action_horizon = 2
    assert PolicyRunner(pol).action_horizon == 2
    assert PolicyRunner(pol, action_horizon=0).action_horizon == 0
    seen = []

    def convert(chunk, obs):
        seen.append(obs.step)
        return np.zeros((len(chunk), 6))

    runner = PolicyRunner(pol, convert=convert)
    runner.reset("x")
    assert np.all(runner.step(_obs(step=3)) == 0) and seen == [3]


def test_replay_validates_shape():
    with pytest.raises(ValueError):
        make_policy("replay", SO101, actions=np.zeros((3, 5)))
