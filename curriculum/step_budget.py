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


def assign_confidence(spec, pool, report):
    extra = report["confirmation"]
    records = extra["evidence"]
    expected = {e["index"] for e in pool if category(e)}
    if (len(records) != len(expected) or {r["index"] for r in records} != expected
            or any(not 0 <= r["hits"] <= r["trials"] <= spec["confirm_rounds"] for r in records)
            or extra["complete"] != all(r["trials"] == spec["confirm_rounds"] for r in records)
            or not 0 <= extra["steps"] <= spec["confirm_cap"]
            or not 0 <= report["steps"] - extra["steps"] <= spec["allowance"]):
        raise ValueError("Inconsistent confirmation evidence")
    if extra["complete"] and spec["use_confidence"]:
        hits = {r["index"]: r["hits"] for r in records}
        for entry in pool:
            if category(entry):
                entry["confidence"] = 1 + hits[entry["index"]] / spec["confirm_rounds"]


def priority(spec, entry):
    if not category(entry):
        return 1.0
    weight = entry["confidence"]
    if spec.get("use_recovery"):
        p = (1 + entry["arrivals"]) / (3 + entry["natural"])
        weight *= 4 * p * (1 - p)
    return weight


def remaining(spec, ledger, entry):
    i = category(entry)
    return min(ledger["target"][i] - ledger["used"][i],
               spec["max_uses"] * spec["step_unit"] - entry["used"])


def choose(spec, memory):
    ledger = memory["step_budget"]

    def fraction(entry):
        i = category(entry)
        return ledger["used"][i] / ledger["target"][i]

    active = [e for e in memory["pool"] if remaining(spec, ledger, e) > 0]
    if not active:
        raise ValueError("No available step quota")
    # A priority can affect the order within a class, never the class tie-break.
    selected = category(min(active, key=fraction))
    return min((e for e in active if category(e) == selected),
               key=lambda e: e["used"] / priority(spec, e))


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
