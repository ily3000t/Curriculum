"""Episode metrics shared by deterministic replays and policy evaluation."""

import hashlib
import numpy as np

from .darom import TERMINALS


def fixed_action(_observation):
    return np.array([1.0, 4.0], dtype=np.float32)


def rollout(env, case, policy, *, probe_horizon=None, reference_probe=None):
    screening = case.get("split") == "train" and case.get("phase") == "stage4b"
    if probe_horizon is not None and ((case.get("split") != "probe" and not screening) or probe_horizon < 1):
        raise ValueError("Only probes may use a reduced horizon")
    if reference_probe is not None and (
            probe_horizon is not None or case.get("split") != "probe" or
            reference_probe["steps"] < 1 or any(reference_probe[k] != v for k, v in case.items())):
        raise ValueError("Full probe replay requires the original scenario")
    obs, _ = env.reset(options={"case": case})
    if (case.get("split") == "diagnostic" or screening or
            case.get("phase") in ("stage4a1", "stage4e1", "stage4h4d", "stage4h5c", "stage4h6a", "stage5b1")):
        case = dict(case, initial_observation=hashlib.sha256(obs.tobytes()).hexdigest())
    trace = hashlib.sha256()
    delays = hashlib.sha256()
    velocity = []
    total = interventions = 0
    for step in range(1, 2011):
        if obs.shape != (134,) or not np.isfinite(obs).all():
            raise ValueError("Invalid delayed observation")
        velocity.append(float(obs[2]))
        trace.update(obs.tobytes())
        action = policy(obs)
        if not env.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")
        trace.update(action.tobytes())
        obs, reward, terminated, truncated, info = env.step(action)
        trace.update(np.float64(reward).tobytes())
        delay = info["sampled_delay"]
        if not 0 <= delay <= 20:
            raise ValueError(f"Invalid sampled delay {delay}")
        delays.update(bytes([delay]))
        total += reward
        interventions += info["intervened"]
        if reference_probe is not None and step <= reference_probe["steps"]:
            if step == reference_probe["steps"]:
                prefix = trace.copy()
                prefix.update(obs.tobytes())
                event = info["message"] if terminated or truncated else "Probe Horizon"
                if (event != reference_probe["outcome"] or
                        delays.hexdigest() != reference_probe["delays"] or
                        prefix.hexdigest() != reference_probe["trajectory"]):
                    raise RuntimeError("Probe prefix mismatch")
            elif terminated or truncated:
                raise RuntimeError("Probe ended before reference prefix")
        capped = step == probe_horizon and not (terminated or truncated)
        if terminated or truncated or capped:
            message = "Probe Horizon" if capped else info["message"]
            if not capped and (message not in TERMINALS or terminated == truncated or truncated != (message == "Max Steps")):
                raise ValueError(f"Inconsistent terminal event: {info}")
            trace.update(obs.tobytes())
            jerk = np.diff(velocity, n=2) / 0.1**2
            return dict(**case, outcome=message, steps=step, sim_steps=env.session.steps,
                        reward=total, interventions=interventions, speed=float(np.mean(velocity)),
                        jerk=float(np.mean(jerk)) if jerk.size else None,
                        absolute_jerk=float(np.mean(abs(jerk))) if jerk.size else None,
                        flows=env.session.flows, departures=env.session.departures.hexdigest(),
                        delays=delays.hexdigest(), trajectory=trace.hexdigest(),
                        simulator=env.session.version)
    raise RuntimeError("No terminal event")
