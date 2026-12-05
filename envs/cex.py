"""Adapter running a cex-bench env (github.com/edenhindi/cex-bench) under this
repo's env contract: gymnasium's five-tuple to old gym's four, and its
observation to the dict the wrappers expect.

cex-bench owns what a task is; ids and the split still come from
task_sampler.TaskSampler, so split sizes are set in configs.yaml.
"""
import gym
import numpy as np
from gym import spaces

from cex_bench import contexts

_FLAGS = {
    "is_terminal": spaces.Box(low=0, high=1, shape=(), dtype=bool),
    "is_first": spaces.Box(low=0, high=1, shape=(), dtype=bool),
}


def load_config(name):
    """cex-bench's config by name, with its own names in the error message.

    `bandits` is this repo's env block, `bandit` is cex-bench's config -- the
    singular is easy to miss.
    """
    try:
        return contexts.load_config(name)
    except ValueError as e:
        raise ValueError(
            f"unknown cex_config {name!r}; cex-bench ships "
            f"{contexts.available()}") from e


def _as_gym_space(space):
    # gym 0.23's containers and action wrappers type-check against their own
    # Space classes and reject gymnasium's, so rebuild rather than pass through.
    if isinstance(space, (spaces.Box, spaces.Discrete)):
        return space
    if hasattr(space, "n"):
        return spaces.Discrete(int(space.n))
    return spaces.Box(low=space.low, high=space.high,
                      shape=space.shape, dtype=space.dtype)


def make_sampler(config):
    cfg = load_config(config.cex_config)
    return contexts.env_module(cfg).make_sampler(**cfg["task"])


def check_split_sizes(config):
    """Warn when the split sizes differ from the benchmark's own.

    TaskSampler never calls cex-bench's fingerprint check, so a different total
    is a different task set with nothing else to say so.
    """
    want = {k: int(v) for k, v in load_config(config.cex_config)["splits"].items()}
    got = {"train": int(config.task_train_size),
           "val": int(config.task_val_size),
           "test": int(config.task_test_size)}
    if got == want:
        return None
    return (f"cex-bench {config.cex_config!r} defines splits {want} but this run "
            f"uses {got}: {sum(got.values())} tasks instead of {sum(want.values())}, "
            "so returns are not comparable to the published benchmark.")


class CexEnv(gym.Env):
    """One cex-bench env. Holds no task list, so it cannot invent a task."""

    def __init__(self, cex_config, use_distractor=True, own_trial=False):
        super().__init__()
        cfg = load_config(cex_config)
        kwargs = dict(cfg["env_kwargs"], use_distractor=bool(use_distractor))
        if not own_trial:
            # MetaLearningEnv runs the meta-episodes; with both layers counting, a
            # trial would no longer match the derived batch_length.
            kwargs["episodes_per_trial"] = 1
        self._env = contexts.env_module(cfg).make_env(cfg["task"], tasks=None, **kwargs)

        inner = self._env.observation_space
        if hasattr(inner, "spaces"):  # image envs: already keyed image/state
            self._keys = tuple(inner.spaces)
            inner_spaces = {k: _as_gym_space(v) for k, v in inner.spaces.items()}
        else:
            self._keys = ("image" if len(inner.shape) == 3 else "state",)
            inner_spaces = {self._keys[0]: _as_gym_space(inner)}
        self.observation_space = spaces.Dict({**inner_spaces, **_FLAGS})
        self.action_space = _as_gym_space(self._env.action_space)
        self._discrete = isinstance(self.action_space, spaces.Discrete)

        self._task = None
        self._last_obs = None
        self._terminal = False

    def set_task(self, task):
        self._task = task

    def get_task(self):
        # The int id, never the config: tools.py falls back to -1 on anything it
        # cannot cast, silently making the xi classifier and task probe inert.
        return int(self._task["id"])

    def reset_model(self):
        """Restart the trial, keep the task."""
        self._last_obs, _ = self._env.reset(options={"task": self._task})
        self._terminal = False

    def reset(self, task=None):
        if task is not None:
            self.set_task(task)
        assert self._task is not None, (
            "CexEnv.reset needs a task config on first use -- the env does not "
            "generate tasks")
        self.reset_model()
        return self._obs(is_first=True)

    def step(self, action):
        action = int(action) if self._discrete else np.asarray(action, np.float32)
        obs, reward, terminated, truncated, info = self._env.step(action)
        self._last_obs = obs
        # cex-bench already separates an absorbing state from a step-budget end, so
        # terminated passes through: calling a truncation terminal would tell the
        # world model that value stops at the time limit.
        self._terminal = bool(terminated)
        out = {"task_id": self.get_task()}
        if "episode_end" in info:
            out["episode_end"] = bool(info["episode_end"])
        return self._obs(), float(reward), bool(terminated or truncated), out

    def _obs(self, is_first=False):
        obs = {"is_terminal": self._terminal, "is_first": is_first}
        if isinstance(self._last_obs, dict):
            obs.update({k: np.asarray(self._last_obs[k]) for k in self._keys})
        else:
            obs[self._keys[0]] = np.asarray(self._last_obs)
        return obs
