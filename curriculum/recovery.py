"""Rolling, post-update snapshots for the single-environment SAC-GRU benchmark."""

import json
import random
import shutil
from collections import Counter

import numpy as np
import torch

from .records import digest, write_json

BUFFER_FIELDS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def capture(model, env):
    """Save only initialized replay slots, including wraparound and the open episode."""
    replay = model.replay_buffer
    schedule = env.schedule
    generator, keys, pos, gaussian, value = np.random.get_state()
    return dict(
        parameters=model.get_parameters(), entropy=model.log_ent_coef.detach(),
        steps=model.num_timesteps, updates=model._n_updates, episode_num=model._episode_num,
        last_obs=torch.from_numpy(model._last_obs),
        buffer={k: torch.from_numpy(getattr(replay, k)[:replay.size()]) for k in BUFFER_FIELDS},
        actions=torch.from_numpy(np.asarray(env.actions, dtype=np.float32)),
        level=env.level, active_case=env.case, memory=getattr(schedule, "memory", None),
        episodes=env.episodes, outcomes=dict(env.outcomes),
        episode_return=float(env.episode_return), warmup=env.warmup_steps,
        top=schedule.top, probes=schedule.probe_steps, control=dict(schedule.control),
        starts=dict(schedule.episodes), sampler=schedule.rng.bit_generator.state,
        action_rng=model.action_space.np_random.bit_generator.state,
        python=random.getstate(), numpy=(generator, keys.tolist(), pos, gaussian, value),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None,
    )


def restore(state, model, env):
    """Reconstruct SUMO and Gym's monitor by replaying only the active episode."""
    steps = state["steps"]
    replay = model.replay_buffer
    size = min(steps, replay.buffer_size)
    if steps != sum(state["control"].values()) or len(state["actions"]) > size:
        raise ValueError("Inconsistent replay counters")
    for k in BUFFER_FIELDS:
        target = getattr(replay, k)[:size]
        data = state["buffer"][k].numpy()
        if target.shape != data.shape or target.dtype != data.dtype:
            raise ValueError(f"Unexpected replay field {k}")
        target[:] = data
    replay.full = steps >= replay.buffer_size
    replay.pos = steps % replay.buffer_size
    model.set_parameters(state["parameters"], exact_match=True)
    with torch.no_grad():
        model.log_ent_coef.copy_(state["entropy"])
    model.num_timesteps = steps
    model._n_updates = state["updates"]
    model._episode_num = state["episode_num"]

    env.episodes = state["episodes"] - 1
    env.replay_level = state["level"]
    env.case = state["active_case"]
    vec = model.get_env()
    # Reconstruct SUMO only. The snapshot already includes every charged action.
    env.restoring = True
    obs = vec.reset()
    actions = state["actions"].numpy()
    for i, action in enumerate(actions, start=steps - len(actions)):
        slot = i % replay.buffer_size
        if not np.array_equal(obs, replay.observations[slot]):
            raise RuntimeError(f"SUMO observation mismatch at step {i}")
        obs, reward, done, _ = vec.step(action[None])
        if done[0] or not np.array_equal(reward, replay.rewards[slot]):
            raise RuntimeError(f"SUMO event or reward mismatch at step {i}")
    if not np.array_equal(obs, state["last_obs"].numpy()) or env.episode_return != state["episode_return"]:
        raise RuntimeError("Reconstructed episode differs from snapshot")
    model._last_obs = obs
    model._last_episode_starts = np.array([not len(actions)])
    env.restoring = False
    replayed = env.warmup_steps + len(actions)
    env.warmup_steps = state["warmup"]
    env.outcomes = Counter(state["outcomes"])
    schedule = env.schedule
    if state["memory"] is not None:
        schedule.memory = state["memory"]
    schedule.top = state["top"]
    schedule.probe_steps = state["probes"]
    schedule.control = Counter(state["control"])
    schedule.episodes = Counter(state["starts"])
    schedule.rng.bit_generator.state = state["sampler"]
    model.action_space.np_random.bit_generator.state = state["action_rng"]
    random.setstate(state["python"])
    generator, keys, pos, gaussian, value = state["numpy"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), pos, gaussian, value))
    torch.set_rng_state(state["torch_cpu"])
    if model.device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], model.device)
    return replayed


def identity(directory, manifest):
    config = manifest["config"]
    return dict(git=manifest["git"], environment=manifest["environment"],
                packages=digest(directory / "requirements.txt"), resolved=config["resolved"],
                inputs=config["scenario_file_hashes"], scenarios=config["split_manifest_sha256"])


def evidence(history, cfg):
    for item in history:
        t = item["budget"]
        yield f"budget-{t}.zip"
        yield f"validation-{t}/episodes-{cfg['validation_seed']}.jsonl"
        if "next_selection" in item:
            yield f"probe-{t}/episodes-{cfg['seed']}.jsonl"
        if "screen" in item:
            yield f"screen-{t}/episodes-{cfg['seed']}.jsonl"
            yield f"screen-{t}/commands.jsonl"


def save(directory, manifest, model, env, progress):
    """Publish a new pointer only after the inactive slot is complete and hashed."""
    pointer = directory / "resume.json"
    slot = 1 - json.loads(pointer.read_text())["slot"] if pointer.exists() else 0
    path = directory / f"resume-{slot}.pt"
    cfg = manifest["config"]["resolved"]
    # The ledger can grow after this checkpoint. Freeze its prefix inside the snapshot.
    state = capture(model, env)
    state.update(identity=identity(directory, manifest), ledger=(directory / "training.jsonl").read_bytes(),
                 progress=json.dumps(progress, allow_nan=False),
                 files={name: digest(directory / name) for name in evidence(progress["history"], cfg)})
    torch.save(state, path)
    write_json(pointer, dict(slot=slot, sha256=digest(path), steps=model.num_timesteps,
                             budget=env.schedule.spent, episode_steps=env.length))


def load(source, directory, manifest):
    pointer = json.loads((source / "resume.json").read_text())
    slot = pointer["slot"]
    if slot not in (0, 1):
        raise ValueError("Invalid resume slot")
    path = source / f"resume-{slot}.pt"
    if digest(path) != pointer["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity(directory, manifest):
        raise ValueError("Resume requires the same Git revision, software, settings and scenarios")
    if state["steps"] != pointer["steps"] or state["steps"] + state["probes"] != pointer["budget"]:
        raise ValueError("Snapshot pointer mismatch")
    progress = json.loads(state.pop("progress"))
    for name in evidence(progress["history"], manifest["config"]["resolved"]):
        if digest(source / name) != state["files"][name]:
            raise ValueError(f"Changed prior evidence: {name}")
        dest = directory / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source / name, dest)
    (directory / "training.jsonl").write_bytes(state.pop("ledger"))
    write_json(directory / "curve.json", progress["history"])
    manifest["resume"] = dict(source=source.name, **pointer)
    return state, progress
