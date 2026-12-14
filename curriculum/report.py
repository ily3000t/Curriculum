"""Readable pilot status and per-seed development results."""

import argparse
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(directory, batch):
    cfg = batch["config"]
    total = len(batch["jobs"]) * cfg["steps"]
    spent = count = 0
    table = []
    for job in batch["jobs"]:
        status = job["status"]
        row = [str(job["seed"]), job["method"], status]
        metrics = ["—"] * 5
        done = probes = 0
        if status == "completed":
            summary = read(directory.parent / job["run_id"] / "summary.json")
            done, probes = summary["training_steps"], summary["probe_steps"]
            validation = summary["final_validation"]
            outcomes = validation["outcomes"]
            events = ("Arrived", "Collision", "Max Steps", "Emergency Stopping")
            metrics = [f"{summary['validation_auc']:.4f}"] + [str(outcomes[k]["count"]) for k in events]
            count += 1
        elif job["attempts"]:
            attempt = job["attempts"][-1]
            if attempt.get("run_id"):
                path = directory.parent / attempt["run_id"] / "progress.json"
                if path.is_file():
                    progress = read(path)
                    done, probes = progress["training_steps"], progress["probe_steps"]
        spent += done + probes
        row.extend([f"{done:,}", f"{probes:,}", *metrics])
        table.append("| " + " | ".join(row) + " |")
    return "\n".join([
        "# SUMO 课程学习预实验", "",
        f"队列 `{batch['status']}`，完成 {count}/{len(table)} 组。已记录 {spent:,} / {total:,} 个预算步。", "",
        f"每次验证固定 {cfg['validation_episodes']} 个 Hard 场景。AUC 是到达率曲线的归一化面积。",
        "末四列为最后一次验证的回合数。未完成组不参与比较。", "",
        "| 种子 | 方法 | 状态 | 训练步 | 探测步 | AUC | 到达 | 碰撞 | 超时 | 紧急停车 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *table, "", f"运行提交 `{batch['sha']}`。详见 [队列记录](queue.json)。", "",
    ])


def publish_report(directory, batch):
    tmp = directory / "report.tmp"
    tmp.write_text(render(directory, batch), encoding="utf-8")
    try:
        tmp.replace(directory / "report.md")
    except PermissionError:
        # An editor on Windows may lock this optional view. The JSON ledger is authoritative.
        print("Report is locked, use curriculum.report to read the latest progress", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    sys.stdout.reconfigure(encoding="utf-8")
    print(render(directory, read(directory / "queue.json")))
