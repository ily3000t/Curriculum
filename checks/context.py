"""Measure document scope, lookup coverage and executable checks. No language model is scored."""

import argparse
import copy
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from curriculum.provenance import validate
from .repository import BASE, PROTOCOLS, git, need, ref

CUTOFF = "20261227T045722.734428Z"
# Queries and required concepts. A hit requires all concepts in a single passage.
QUESTIONS = {
    "新功能从哪里开分支": ("research-development", "sky/"),
    "哪一版是保底基线": ("main", "4f"),
    "提交如何拆分": ("单一职责|一件事|原子", "提交"),
    "大规模重构前怎么恢复": ("大改|重构", "恢复"),
    "什么时候打标签": ("里程碑", "复现", "带说明"),
    "用户的本地改动如何处理": ("保留", "用户改动", "历史"),
    "认证失败还能再试吗": ("认证", "停止重试|不重试", "不改凭据", "手动同步"),
    "哪些事情先找用户确认": ("目标", "保护", "预算", "不可恢复", "先问|询问"),
    "工程合入需要什么证据": ("测试", "真实试跑"),
    "研究如何验收": ("固定八|8个|八个", "复算", "负结果"),
    "没有验收的工作合并到哪里": ("未.*验收", "留在", "分支"),
    "如何区分实验来源": ("论文", "权重", "重训", "迁移"),
    "数据不一致以谁为准": ("用户", "最新指定", "来源"),
    "如何判断学习曲线好坏": ("全程.*最终", "到达率", "碰撞率", "局部"),
    "开发种子再次使用能称为独立复验吗": ("复用", "不能", "独立复验"),
}


def role(path):
    p = Path(path)
    name = p.name.lower()
    if name in {"agents.md", "agents.override.md", "claude.md", "copilot-instructions.md",
                ".cursorrules", "skill.md", "gemini.md"} or any(
                x in p.parts for x in (".cursor", ".agents", ".codex", "skills", "instructions")):
        return "instructions"
    if path in PROTOCOLS:
        return "frozen"
    if p.suffix.lower() in (".md", ".mdc", ".rst", ".adoc", ".txt") and name != "requirements.txt":
        if path.startswith("summaries/"):
            return "report"
        if path.startswith("docs/stage-"):
            return "protocol"
        return "reference"
    if p.suffix == ".py":
        return "code"
    return "structured"


def inventory(revision):
    rows = {}
    for entry in git("ls-tree", "-rlz", revision).split(b"\0")[:-1]:
        info, raw = entry.split(b"\t", 1)
        path = raw.decode()
        rows[path] = dict(role=role(path), bytes=int(info.split()[-1]))
    return rows


def measure(text):
    lines = text.casefold().splitlines()
    hits = [q for q, patterns in QUESTIONS.items() if any(
        all(re.search(pattern, line) for pattern in patterns) for line in lines)]
    return dict(chars=len(text), bytes=len(text.encode()), found=len(hits), missing=sorted(QUESTIONS.keys()-set(hits)))


def ablate(current):
    original = git("show", BASE+":AGENTS.md").decode()
    lines = original.splitlines()
    results = {"original": measure(original), "current": measure(current)}
    for line in current.splitlines():
        title = re.match(r"\*\*(.+?)\*\*", line)
        if title:
            results["without-"+title[1]] = measure(current.replace(line+"\n", ""))
    for key, number in [("branding", 3), ("commit", 11), ("manifest", 18), ("outputs", 19)]:
        results["add-"+key] = measure(current+"\n"+lines[number-1]+"\n")
    return results


def records(root):
    """Use only completed historical runs through 4H.6B. Never write to a source."""
    paths = sorted(f for f in root.glob("*/run.json") if f.parent.name.split("-")[0] <= CUTOFF)
    inventory, entries, mutations = {}, 0, Counter()
    for path in paths:
        data = path.read_bytes()
        record = json.loads(data)
        if record["status"] != "completed":
            continue
        entries += validate(path.parent, record)
        inventory[path.parent.name] = hashlib.sha256(data).hexdigest()
        for field, key, bad in (
                ("git", "commit_sha", "truncated"), ("git", "dirty", True),
                ("git", "upstream_sha", None), ("config", "resolved", {}),
                ("seeds", "torch", None), ("command", "argv", []), ("environment", "sumo", None),
                ("config", "split_manifest_sha256", "0"*64), ("config", "summary_sha256", "0"*64)):
            item = copy.copy(record)
            item[field] = dict(item[field], **{key: bad})
            try:
                validate(path.parent, item)
            except (ValueError, KeyError):
                mutations[key] += 1
            else:
                raise ValueError(f"Mutation accepted: {key} for {path.parent.name}")
    need(inventory, "No archived evidence")
    return dict(completed=len(inventory), entries=entries, rejected=dict(mutations),
                manifest_set_sha256=hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest())


def report(revision="HEAD"):
    files = inventory(BASE)
    docs = {k: v for k, v in files.items() if v["role"] not in ("structured", "code")}
    return dict(baseline=BASE, scanned=len(files), counts=dict(Counter(item["role"] for item in files.values())),
                documents=docs, instructions=[k for k, v in inventory(revision).items() if v["role"] == "instructions"],
                questions=len(QUESTIONS), comparison=ablate(git("show", revision+":AGENTS.md").decode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="read historical SUMO runs and mutate copies in memory")
    args = parser.parse_args()
    need(not git("status", "--porcelain"), "Commit the measured revision first")
    revision = ref("HEAD")
    out = Path("runs") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-context")
    out.mkdir(parents=True)
    meta = dict(purpose="context-audit", status="running", git=dict(commit_sha=revision, dirty=False),
                config=dict(baseline=BASE, cutoff=CUTOFF, archive=str(args.archive) if args.archive else None,
                            queries=QUESTIONS), seeds=dict(random=None, mode="deterministic exhaustive"),
                command=dict(argv=[sys.executable, *sys.orig_argv[1:]], cwd=str(Path.cwd())),
                environment=dict(python=platform.python_version(), os=platform.platform(),
                                 git=git("--version").decode().strip()))
    path = out / "audit.json"
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    try:
        data = report(revision)
        if args.archive:
            data["archive"] = records(args.archive)
        payload = json.dumps(data, indent=2, ensure_ascii=False).encode()
        (out/"summary.json").write_bytes(payload)
        meta.update(status="completed", summary_sha256=hashlib.sha256(payload).hexdigest())
        print(out, data["counts"], data.get("archive"))
        for key, value in data["comparison"].items():
            print(key, value["chars"], value["bytes"], value["found"])
    except BaseException:
        meta["status"] = "failed"
        raise
    finally:
        path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
