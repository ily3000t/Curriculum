"""Bind the original DAROM environment to one seeded SUMO session per process."""

import hashlib
import importlib
import os
import sys
from contextlib import contextmanager

import gymnasium as gym
import numpy as np

from .records import DAROM, simulation_args

TERMINALS = ("Arrived", "Collision", "Max Steps", "Emergency Stopping")
_BINDINGS = None


def upstream_module(name):
    # DAROM uses a namespace package, resolved from sys.path on every import.
    sys.path.insert(0, str(DAROM))
    try:
        module = importlib.import_module(f"src.{name}")
        if not os.path.samefile(module.__file__, DAROM / "src" / f"{name}.py"):
            raise ImportError(f"Unexpected module path for src.{name}")
        return module
    finally:
        sys.path.pop(0)


def load_modules():
    global _BINDINGS
    if _BINDINGS is None:
        _BINDINGS = tuple(upstream_module(name) for name in
                          ("merging", "safety_controller", "utils", "wrapper"))
    return _BINDINGS


class LocalNumpy:
    """Delegate upstream NumPy calls except for the independent random stream."""

    def __getattr__(self, key):
        return getattr(np, key)


class VehicleAPI:
    """The libsumo C++ binding rejects numpy.float32 for a double parameter."""

    def __init__(self, vehicle):
        self.vehicle = vehicle

    def __getattr__(self, key):
        return getattr(self.vehicle, key)

    def setAcceleration(self, vehicle, acceleration, duration):
        return self.vehicle.setAcceleration(vehicle, float(acceleration), duration)


class Session:
    """Override only process startup, teardown and instrumentation for upstream TraCI."""

    def __init__(self, backend):
        if backend == "libsumo":
            import libsumo as api
        elif backend == "traci":
            import traci as api
        else:
            raise ValueError(backend)
        self.api = api
        self.vehicle = VehicleAPI(api.vehicle)
        self.open = False

    def __getattr__(self, key):
        return getattr(self.api, key)

    def start(self, _upstream_args):
        self.departures = hashlib.sha256()
        self.flows = [0] * 5
        self.steps = 0
        self.api.start(self.args)
        self.open = True
        self.version = self.api.getVersion()[1]
        if "1.22.0" not in self.version:
            raise RuntimeError(f"Unexpected simulator: {self.version}")

    def simulationStep(self):
        self.api.simulationStep()
        self.steps += 1
        if self.steps > 2010:
            raise RuntimeError("Episode exceeded the upstream simulation time limit")
        for vehicle in self.api.simulation.getDepartedIDList():
            self.departures.update(f"{self.steps}:{vehicle}\n".encode())
            if vehicle.startswith("f_"):
                self.flows[int(vehicle[2])] += 1

    def close(self):
        if self.open:
            self.api.close()
            self.open = False


class SeededEnv(gym.Wrapper):
    def __init__(self, env, session, directory, safety):
        super().__init__(env)
        self.session = session
        self.directory = directory
        self.safety = safety
        self.case = None

    def reset(self, *, seed=None, options=None):
        if not options or "case" not in options:
            raise ValueError("reset requires options={'case': scenario(...)}")
        case = self.case = options["case"]
        merging, _, _, wrapper = load_modules()
        merging.np.random = np.random.RandomState(case["behavior"])
        wrapper.np.random = np.random.RandomState(case["delay"])
        self.session.args = simulation_args(case, self.directory)
        self.unwrapped.seed = case["sumo"]
        self.action_space.seed(case["sumo"])
        self.raw, info = self.env.reset(seed=case["sumo"])
        return np.asarray(self.raw, dtype=np.float32), info

    def step(self, action):
        merging, controller, _, _ = load_modules()
        applied = action
        if self.safety:
            applied, _ = controller.safetyCheck(action, self.raw, True, "all")
        changed = merging.parseAction(applied) != merging.parseAction(action)
        self.raw, reward, terminated, truncated, info = self.env.step(applied)
        info.update(intervened=bool(changed), sampled_delay=int(self.env.current_observation_delay))
        return np.asarray(self.raw, dtype=np.float32), float(reward), terminated, truncated, info


@contextmanager
def open_env(directory, backend="libsumo", safety=False, delay_mode="uniform"):
    """The upstream module uses global TraCI. Never interleave two envs in one process."""
    if not os.environ.get("SUMO_HOME"):
        raise RuntimeError("Set SUMO_HOME to your SUMO 1.22.0 installation")
    merging, _, utils, wrapper = load_modules()
    if isinstance(merging.traci, Session):
        raise RuntimeError("Use a separate process for each active DAROM environment")
    session = Session(backend)
    original = merging.traci, utils.traci, merging.np, wrapper.np
    try:
        merging.traci = utils.traci = session
        merging.np, wrapper.np = LocalNumpy(), LocalNumpy()
        base = merging.Merging(seed=0, render_mode="none")
        delayed = wrapper.DelayWrapper(base, max_delay=20, mode="all", delay_mode=delay_mode)
        yield SeededEnv(delayed, session, directory, safety)
    finally:
        session.close()
        merging.traci, utils.traci, merging.np, wrapper.np = original
