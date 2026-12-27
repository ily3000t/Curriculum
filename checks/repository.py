"""Check the index, commit subjects and outgoing refs. Uses only Git and Python 3.10+."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

BASE = "95165e75ca30c6344bf210b166adf5dfca2fbf02"
STABLE = "2b6a9ed45de86777b77c97bc4fbe6916f2a1f9fb"
TARGET = "research-development"
PROTOCOLS = tuple(f"docs/stage-4h{stage}.md" for stage in ("4c", "5", "6a", "6b"))
SUBJECT = re.compile(r"(?:build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test)"
                     r"(?:\([\w./-]+\))?!?: (\S.*)")
VAGUE = {"update", "updatecode", "fix", "fixbug", "bugfix", "changes", "wip",
         "test", "misc", "修改", "更新", "修复", "更新代码"}
RESTRICTED = re.compile(r"(^|/)(?:runs|external|raw_results|logs|checkpoints?|trajectories|"
                        r"replay_buffers|weights|results|outputs|data/raw)(/|$)|"
                        r"(^|/)(?:id_rsa|id_ed25519|credentials\.json|\.env(?!\.example$)(?:\..*)?)$|"
                        r"\.(?:pem|key|p12|log|ckpt|pt|pth|safetensors|onnx|pkl|npz|npy|parquet|zip)$",
                        re.I)


def need(ok, description):
    if not ok:
        raise ValueError(description)


def git(*args, data=None, accepted=(0,)):
    p = subprocess.run(["git", *args], input=data, capture_output=True)
    need(p.returncode in accepted, p.stderr.decode(errors="replace") or f"git {args[0]} failed")
    return p.stdout


def ref(name):
    return git("rev-parse", "--verify", name).decode().strip()


def subject(line):
    match = SUBJECT.fullmatch(line.strip())
    need(match, "Use a Conventional Commit with an action and object")
    words = re.sub(r"[\W_]", "", match[1]).casefold()
    need(words and words not in VAGUE, "Describe the change")


def topic(name):
    need(name.startswith("sky/") and len(name) > 4, "Expected a sky/ topic branch")


def pull_request(base, head):
    need(base == TARGET, "Wrong pull request target")
    topic(head)


def stable(revision):
    need(ref(revision+"^{tree}") == ref(STABLE+"^{tree}"), "4F tree changed")


def research():
    local = git("branch", "--list", "--format=%(refname)", TARGET).strip()
    return TARGET if local else "origin/" + TARGET


def branch():
    name = git("branch", "--show-current").decode().strip()
    if name == TARGET:
        merge = Path(os.fsdecode(git("rev-parse", "--git-path", "MERGE_HEAD").strip()))
        need(merge.is_file(), "No direct commits on research-development")
    else:
        topic(name)
        common = git("merge-base", "HEAD", research()).decode().strip()
        git("merge-base", "--is-ancestor", BASE, common)


def changes(base=None, head=None, expected=None):
    scope = ["--cached"] if base is None else [base, head]
    git("diff", "--check", *scope)
    changed = git("diff", "--no-renames", "--name-only", "-z", *scope).split(b"\0")[:-1]
    if expected is not None:
        need(set(map(os.fsdecode, changed)) == set(expected), "Unexpected or missing staged file")
    for path in PROTOCOLS:
        reference = (head or "") + ":" + path
        need(ref(reference) == ref(BASE+":"+path), f"Frozen protocol changed: {path}")
    paths = git("diff", "--no-renames", "--name-only", "--diff-filter=ACMT", "-z", *scope)
    if not paths:
        return
    ignored = git("check-ignore", "--no-index", "-z", "--stdin", data=paths, accepted=(0, 1))
    need(not ignored, "Ignored file in commit: " + os.fsdecode(ignored.split(b"\0")[0]))
    for raw in paths.split(b"\0")[:-1]:
        name = os.fsdecode(raw)
        need(not RESTRICTED.search(name), f"Local artifact or credential: {name}")
        obj = (head or "") + ":" + name
        need(git("cat-file", "-t", obj).strip() == b"blob", f"External tree: {name}")
        size = int(git("cat-file", "-s", obj))
        if name.startswith("summaries/") or re.search("trajectory|replay_buffer", name, re.I):
            need(size <= 1024 * 1024, f"Large experiment output: {name}")
        if size <= 1024 * 1024:
            data = git("cat-file", "blob", obj)
            need(not re.search(rb"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----|"
                               rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{50,})", data),
                 f"Possible credential: {name}")


def commits(base, head, destination):
    git("merge-base", "--is-ancestor", BASE, head)
    git("merge-base", "--is-ancestor", base, head)
    if destination == TARGET:
        revs = git("rev-list", "--first-parent", "--parents", base+".."+head).splitlines()
        need(all(len(r.split()) == 3 for r in revs) and
             (not revs or revs[-1].split()[1].decode() == base), "Only merge commits on research-development")
    else:
        topic(destination)
    for line in git("log", "--format=%s", base+".."+head).decode().splitlines():
        subject(line)
    changes(base, head)


def push(lines):
    for line in lines:
        _, new, remote, old = line.split()
        need(new.strip("0"), "Ref deletion requires separate review")
        if remote.startswith("refs/tags/"):
            need(not old.strip("0") and git("cat-file", "-t", new).strip() == b"tag",
                 "Only new annotated milestones")
            git("merge-base", "--is-ancestor", new+"^{}", research())
            continue
        need(remote.startswith("refs/heads/"), "Unexpected remote namespace")
        name = remote.removeprefix("refs/heads/")
        need(name != "main", "4F is protected")
        base = old if old.strip("0") else git("merge-base", research(), new).decode().strip()
        commits(base, new, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "message", "push", "ci", "status"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    if args.action == "index":
        branch()
        changes(expected=args.args or None)
    elif args.action == "message":
        branch()
        subject(Path(args.args[0]).read_text(encoding="utf8").split("\n", 1)[0])
    elif args.action == "push":
        push(sys.stdin)
    elif args.action == "status":
        stable("origin/main")
        print(git("status", "-sb").decode(), git("branch", "-vv").decode(), sep="")
    else:
        stable("origin/main")
        destination, base, head = args.args[:3]
        if len(args.args) == 4:
            pull_request(destination, args.args[3])
            destination = args.args[3]
        first = not base.strip("0")
        if first:
            base = "origin/" + TARGET
        if first or len(args.args) == 4:
            base = git("merge-base", base, head).decode().strip()
        commits(base, head, destination)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
