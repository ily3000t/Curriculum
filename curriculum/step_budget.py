"""Charge actual SAC actions, keeping administrative truncation separate from SUMO."""

LIMIT = "Rehearsal Budget"
UNIT = 128


def allocation(spec, size, regression_slots):
    slots = size * spec["slots_per_case"]
    if not 0 <= regression_slots <= slots:
        raise ValueError("Invalid regression slots")
    total = min(spec["step_cap"], slots * spec["step_unit"])
    priority = (2 * total * regression_slots + slots) // (2 * slots) if slots else 0
    return dict(target=[total-priority, priority], used=[0, 0], truncated=[0, 0])


def category(entry):
    return int(entry["previous"] == "Arrived")


def remaining(spec, ledger, entry):
    i = category(entry)
    return min(ledger["target"][i] - ledger["used"][i],
               spec["max_uses"] * spec["step_unit"] - entry["used"])


def choose(spec, memory):
    ledger = memory["step_budget"]

    def order(entry):
        i = category(entry)
        return ledger["used"][i] / ledger["target"][i], entry["used"]

    active = [e for e in memory["pool"] if remaining(spec, ledger, e) > 0]
    if not active:
        raise ValueError("No available step quota")
    return min(active, key=order)


def charge(spec, memory, case, steps):
    ledger = memory["step_budget"]
    entry = next(p for p in memory["pool"] if p["index"] == case["index"])
    i = category(entry)
    if case["regression"] != bool(i) or not 0 <= steps <= remaining(spec, ledger, entry):
        raise ValueError("Rehearsal step overrun or category mismatch")
    entry["used"] += steps
    ledger["used"][i] += steps
    memory["remaining"] -= steps


def report(memory):
    ledger = memory["step_budget"]
    result = {}
    for i, name in enumerate(("ordinary", "regression")):
        pool = [e for e in memory["pool"] if category(e) == i]
        used = sum(e["used"] for e in pool)
        if used != ledger["used"][i] or used > ledger["target"][i]:
            raise ValueError("Inconsistent class accounting")
        result[name] = dict(target=ledger["target"][i], used=used,
                            unspent=ledger["target"][i]-used, truncated=ledger["truncated"][i],
                            started=sum(e["uses"] for e in pool), distinct=sum(e["used"] > 0 for e in pool),
                            max_steps=max((e["used"] for e in pool), default=0))
    if (sum(ledger["used"]) != memory["rehearsal_steps"]
            or sum(ledger["target"]) - sum(ledger["used"]) != memory["remaining"]):
        raise ValueError("Inconsistent rehearsal accounting")
    return result
