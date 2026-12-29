"""Observe SB3's sampled indices. No extra draws from the learner's generators."""

import argparse
import hashlib
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from . import recovery, stage4k1 as k1
from .audit import lines, read, require
from .darom import open_env
from .matched_audit import load_state
from .model import policy_kwargs
from .records import ROOT, digest, experiment, initialize_rng, scenario, write_json
from .stage4h4b import snapshot
from .stage4h6c import check_environment
from .stratified_traffic import MeteredEpisodes, StratifiedSchedule
from .verify_resume import compare_state


class Draws:
    """One column per replay slot. Timestamps let us recover exact sums of ages."""

    def __init__(self, cfg, enabled=True):
        self.t = cfg["prefix"]
        self.width = cfg["sac"]["batch_size"]
        self.edges = (cfg["pivot"], cfg["late"])
        self.chain = bytes(32)
        self.enabled = enabled
        self.count = np.zeros((3, cfg["steps"]), dtype=np.int32)
        self.when = np.zeros_like(self.count, dtype=np.int64)

    def observe(self, indices, t):
        require(t == self.t+1 and indices.shape == (self.width,) and
                0 <= indices.min() <= indices.max() < t <= self.count.shape[1], "Unexpected replay read")
        self.t = t
        self.chain = hashlib.sha256(self.chain + indices.astype("<i4").tobytes()).digest()
        if self.enabled:
            phase = int(t > self.edges[0])+int(t > self.edges[1])
            np.add.at(self.count[phase], indices, 1)
            np.add.at(self.when[phase], indices, t)

    def attach(self, buf):
        require(not buf.full and buf.n_envs == 1 and buf.buffer_size > self.count.shape[1] and
                not buf.optimize_memory_usage and self.t == buf.pos, "Incompatible replay layout")
        original = buf._get_samples

        def observed(batch_inds, env=None):
            self.observe(batch_inds, buf.pos)
            return original(batch_inds, env=env)
        buf._get_samples = observed

    def save(self, path):
        np.savez(path, t=self.t, chain=self.chain.hex(), count=self.count, when=self.when)
        return digest(path)

    def load(self, path, sha):
        require(digest(path) == sha, "Draw record changed")
        with np.load(path, allow_pickle=False) as a:
            self.t = int(a["t"])
            self.chain = bytes.fromhex(str(a["chain"]))
            self.count[:] = a["count"]
            self.when[:] = a["when"]
        return self

    def check(self, other):
        require(self.t == other.t and self.chain == other.chain and
                np.array_equal(self.count, other.count) and np.array_equal(self.when, other.when),
                "Different minibatches or counts")


def reconstruct(cfg, before, after):
    """Recreate chronological single-env, non-wrapping SB3 samples using a private RNG."""
    rng = np.random.RandomState(0)
    rng.set_state(before["numpy"])
    meter = Draws(cfg)
    require(before["steps"] == meter.t and after["updates"]-before["updates"] ==
            after["steps"]-meter.t, "Unexpected update schedule")
    for t in range(meter.t+1, after["steps"]+1):
        meter.observe(rng.randint(0, t, size=meter.width), t)
    state = list(rng.get_state())
    state[1] = state[1].tolist()
    compare_state(state, after["numpy"])
    return meter


@contextmanager
def learner(folder, cfg, schedule, state, ledger):
    initialize_rng(cfg["seed"])
    folder.mkdir(exist_ok=True)
    target = folder/"training.jsonl"
    target.write_bytes(ledger.read_bytes())
    with target.open("a", encoding="utf-8") as journal, (folder/"training.log").open("a") as log, \
            redirect_stdout(log), open_env(folder) as raw:
        env = MeteredEpisodes(raw, folder, cfg["seed"], journal, schedule=schedule)
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                    device=cfg["device"], **cfg["sac"])
        require(model.device.type == "cuda", "No CPU fallback")
        cost = recovery.restore(state, model, env)
        yield model, env, dict(steps=cost, argv=raw.session.args, at=state["steps"])


def run(reg):
    src = k1.registered(reg)[str(k1.PILOT)]
    cfg = src["config"]
    fork = ROOT/"runs"/cfg["source"]/"hard"
    n = 256
    with experiment("stage4k2-accounting", dict(cfg, controls=n, registration=digest(reg/"run.json")),
                    [scenario("train", cfg["seed"], "hard", 0)],
                    deviations=["Engineering only. Common read-only index fingerprint in both runs."]) as (d, meta):
        check_environment(d, meta, src)
        meta["command"].update(simulation_argv=[], training_argv_ledgers=[])
        meta["seeds"].update(train=cfg["seed"], curriculum=cfg["curriculum_seed"])
        results, states, rows = {}, [], []
        for mode in ("witness", "counted"):
            folder = d/mode
            meter = Draws(cfg, mode == "counted")
            with learner(folder, cfg, StratifiedSchedule("hard", cfg),
                         load_state(fork, "fork", src["fork"]), fork/"fork.jsonl") as (model, env, restore):
                meter.attach(model.replay_buffer)
                model.learn(n, reset_num_timesteps=False)
                ptr = snapshot(folder, "end", model, env)
            states.append(load_state(folder, "end", ptr))
            row = lines(folder/"training.jsonl")
            meta["command"]["training_argv_ledgers"].append(mode+"/training.jsonl")
            meta["command"]["simulation_argv"].extend(r.pop("argv") for r in row if "argv" in r)
            rows.append(row)
            results[mode] = dict(pointer=ptr, restore=restore, chain=meter.chain.hex(),
                                 draws=int(meter.count.sum()))
            write_json(d/"run.json", meta)
        compare_state(*states)
        compare_state(*rows)
        expected = reconstruct(cfg, load_state(fork, "fork", src["fork"]), states[1])
        expected.check(meter)
        require(results["witness"]["chain"] == results["counted"]["chain"] and
                results["counted"]["draws"] == n*meter.width, "Index mismatch")
        legacy = load_state(fork, "end", read(fork/"end.json"))
        for key, x in states[1]["buffer"].items():
            compare_state(legacy["buffer"][key][:meter.t], x)
        write_json(d/"summary.json", results)
        print("Matched learner, optimizer, RNG, replay, ledger and historical transitions.",
              results["counted"]["draws"], meter.chain.hex())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    run(parser.parse_args().registration)
