"""DAROM's GRU architecture and tensor-only checkpoint import."""

import io
import json
import zipfile

import torch

from .darom import upstream_module
from .records import DAROM, digest

BEST = DAROM / "models" / "GRU-uniform-delay" / "GRU-uniform-delay_best.zip"
BEST_SHA256 = "f3d8521eee9a10584a036ba8f2856381e41f86247df9cca2fc7399850242e13b"
# The published checkpoint expects 21 pairs, even though the wrapper appends 20.
GRU = dict(act_dim=2, hist_len=21, delay_dim=1, features_dim=128, gru_hidden=64)


def policy_kwargs():
    encoder = upstream_module("delay_encoder").DelayAwareGRUEncoder
    return dict(features_extractor_class=encoder, features_extractor_kwargs=GRU.copy())


def checkpoint_info(path=BEST):
    if path == BEST and digest(BEST) != BEST_SHA256:
        raise ValueError("DAROM best checkpoint SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
        if data["policy_kwargs"]["features_extractor_kwargs"] != GRU:
            raise ValueError("Unexpected GRU parameters")
        return {name: data[name] for name in ("num_timesteps", "_total_timesteps", "seed",
                                              "batch_size", "learning_rate")}


def load_policy(env, path=BEST):
    """Do not unpickle SB3's serialized Python objects or optimizer state."""
    from stable_baselines3.sac.policies import SACPolicy
    if path == BEST:
        checkpoint_info()
    policy = SACPolicy(env.observation_space, env.action_space, lambda _: 3e-5, **policy_kwargs())
    with zipfile.ZipFile(path) as archive:
        params = torch.load(io.BytesIO(archive.read("policy.pth")),
                            map_location="cpu", weights_only=True)
    policy.load_state_dict(params, strict=True)
    policy.set_training_mode(False)
    return policy
