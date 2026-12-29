"""Post-update cycle checkpoints, paired with the live replay meter and the episode journal."""

import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from . import stage4k3 as cycles
from .audit import read, require
from .baseline import parameter_hash
from .matched_audit import load_state
from .records import ROOT, digest, write_json
from .stage4h4b import snapshot
from .stage4k2 import Draws, learner
from .verify_resume import compare_state


def milestone(role, t, cfg, events):
    if role in ("natural", "second"):
        return "begin1" if t < cfg["pivot"] else "begin2"
    if role == "background":
        if "begin2" in events:
            return "block2"
        if "begin1" in events:
            return "block1"
    return None


class Milestones(BaseCallback):
    def __init__(self, folder, env, job, cfg, meter):
        super().__init__()
        self.folder, self.env, self.job, self.cfg, self.meter = folder, env, job, cfg, meter

    def save_policy(self, t):
        require(self.model._n_updates == t-self.cfg["sac"]["learning_starts"]
                and t == self.meter.t == self.model.num_timesteps, "Pre-update checkpoint")
        if str(t) not in self.job["checkpoints"]:
            file = self.folder/f"budget-{t}.zip"
            self.model.save(file)
            self.job["checkpoints"][str(t)] = dict(sha256=digest(file), policy=parameter_hash(self.model))

    def _on_rollout_start(self):
        t, events = self.model.num_timesteps, self.job["events"]
        if t == self.cfg["late"]:
            self.save_policy(t)
        if not self.env.length:
            key = milestone(self.env.case["role"], t, self.cfg, events)
            if key and key not in events:
                events[key] = t
                if key.startswith("block") or (key == "begin1" and self.env.case["role"] == "second"):
                    self.save_policy(t)

    def _on_step(self):
        if self.num_timesteps % 500 == 0:
            write_json(self.folder/"progress.json", dict(steps=self.num_timesteps,
                       events=self.job["events"], exposure=self.env.schedule.memory))
        return True


def train(folder, source, arm, pause, resume=None):
    cfg = source["config"]
    meter = Draws(cfg)
    if resume:
        last = read(resume/"latest.json")
        key, job = last["key"], last["job"]
        require(last["arm"] == arm and last["source"] == source["manifest"], "Wrong recovery point")
        state = load_state(resume, key, last["pointer"])
        ledger = resume/(key+".jsonl")
        meter.load(resume/(key+".npz"), last["draws"])
        if resume != folder:
            folder.mkdir(exist_ok=True)
            for t, item in job["checkpoints"].items():
                name = f"budget-{t}.zip"
                require(digest(resume/name) == item["sha256"], "Damaged policy")
                (folder/name).write_bytes((resume/name).read_bytes())
    else:
        owner = ROOT/"runs"/cfg["source"]/"hard"
        state = load_state(owner, "fork", source["fork"])
        ledger = owner/"fork.jsonl"
        job = dict(events={}, checkpoints={}, restores=[], learn_seconds=0.)
    s = cycles.schedule(arm, cfg)
    with learner(folder, cfg, s, state, ledger) as (model, env, cost):
        job["restores"].append(cost)
        require(cost["steps"] == cfg["reset_steps"]+len(state["actions"]), "Wrong recovery cost")
        # Check every freshly restored field before any update. Reuse the active slot only in memory.
        from .recovery import capture
        def cpu(x):
            if isinstance(x, torch.Tensor):
                return x.cpu()
            if isinstance(x, dict):
                return {k: cpu(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [cpu(v) for v in x]
            return x
        compare_state(state, cpu(capture(model, env)))
        del state
        meter.attach(model.replay_buffer)
        monitor = Milestones(folder, env, job, cfg, meter)
        interval = cfg["save_every"]
        for t in range(model.num_timesteps+interval, cfg["steps"]+1, interval):
            start = time.perf_counter()
            model.learn(t-model.num_timesteps, reset_num_timesteps=False, callback=monitor)
            job["learn_seconds"] += time.perf_counter()-start
            require(model.num_timesteps == meter.t == s.spent == t and not s.probe_steps
                    and model._n_updates == t-cfg["sac"]["learning_starts"]
                    and all(torch.isfinite(p).all().item() for p in model.policy.parameters()),
                    "Invalid budget or nonfinite policy")
            if t in cfg["grid"]:
                monitor.save_policy(t)
            if t == cfg["steps"]:
                job["end"] = snapshot(folder, "end", model, env)
                job["draws"] = meter.save(folder/"end.npz")
            else:
                key = f"rolling-{(t//interval)%2}"
                ptr = snapshot(folder, key, model, env)
                sha = meter.save(folder/(key+".npz"))
                write_json(folder/"latest.json", dict(key=key, pointer=ptr, job=job,
                           arm=arm, source=source["manifest"], draws=sha))
                if pause.exists():
                    return dict(job, paused=True)
            write_json(folder/"job.json", job)
        return job
