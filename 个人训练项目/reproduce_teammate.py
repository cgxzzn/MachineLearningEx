"""按组员实验清单顺序复现，并将每项输出隔离保存。"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "teammate_experiments.json"
OUTPUT = HERE / "results" / "组员实验复现"
DATA = {
    "meld": ROOT / "数据" / "MELD",
    "ravdess": ROOT / "数据" / "RAVDESS" / "Audio_Speech_Actors_01-24.zip",
    "ravdess-song": ROOT / "数据" / "RAVDESS" / "Audio_Song_Actors_01-24.zip",
    "deap": ROOT / "数据" / "DEAP" / "data_preprocessed_python.zip",
    "dreamer": ROOT / "数据" / "DREAMER.mat",
}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def command(job, out):
    c = job["config"]
    args = [sys.executable, str(HERE / "main.py"), "--dataset", c["dataset"],
            "--data", str(DATA[c["dataset"]]), "--models", *c["models"]]
    if c["dataset"] in {"deap", "dreamer"}:
        args += ["--target", c["target"]]
    for name in ("seed", "epochs", "batch_size", "learning_rate", "patience",
                 "pooling", "grad_clip", "context_window", "threads"):
        args += ["--" + name.replace("_", "-"), str(c[name])]
    if c.get("text_max_len") is not None:
        args += ["--text-max-len", str(c["text_max_len"])]
    for name in ("eeg_baseline", "svm_tune"):
        if c[name]:
            args.append("--" + name.replace("_", "-"))
    if not c["class_weighting"]:
        args.append("--unweighted")
    return args + ["--device", "cpu", "--output", str(out)]


def metrics_for(out):
    files = list(out.rglob("metrics.csv"))
    if len(files) != 1:
        return [], files
    with files[0].open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle)), files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只检查数据和命令")
    parser.add_argument("--retry-failed", action="store_true", help="重新运行上次失败的项目")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    jobs = json.loads(MANIFEST.read_text(encoding="utf-8"))["jobs"]
    missing = sorted({str(DATA[j["config"]["dataset"]]) for j in jobs
                      if not DATA[j["config"]["dataset"]].exists()})
    if missing:
        parser.error("缺少数据：" + ", ".join(missing))
    if options.dry_run:
        print(f"已检查 {len(jobs)} 项，共 {sum(len(j['config']['models']) for j in jobs)} 个模型；数据文件齐全。")
        for job in jobs:
            command(job, options.output / job["id"])
        return

    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs, 1):
        out = output / job["id"]
        state_path = out / "status.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if state.get("status") == "running" and state.get("run_output"):
            old_rows, old_files = metrics_for(Path(state["run_output"]))
            if len(old_files) == 1 and {row["model"] for row in old_rows} == set(job["config"]["models"]):
                state.update(status="complete", models_found=sorted(row["model"] for row in old_rows),
                             metrics_file=str(old_files[0]), ended_at=datetime.now().astimezone().isoformat())
                save_json(state_path, state)
        if state.get("status") == "complete" or (state.get("status") == "failed" and not options.retry_failed):
            print(f"[{index}/{len(jobs)}] 跳过 {job['id']}：{state['status']}", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        attempt = int(state.get("attempt", 0)) + 1
        run_out = out / f"attempt-{attempt:03d}"
        cmd = command(job, run_out)
        started = time.time()
        state = {"id": job["id"], "status": "running", "started_at": datetime.now().astimezone().isoformat(),
                 "command": cmd, "reference_run": job["source_run"], "attempt": attempt,
                 "run_output": str(run_out)}
        save_json(state_path, state)
        print(f"[{index}/{len(jobs)}] 开始 {job['id']} ({', '.join(job['config']['models'])})", flush=True)
        with (out / "console.log").open("a", encoding="utf-8") as log:
            log.write("\n" + " ".join(cmd) + "\n")
            log.flush()
            rc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
        rows, files = metrics_for(run_out)
        expected = set(job["config"]["models"])
        actual = {r["model"] for r in rows}
        state.update(status="complete" if rc == 0 and actual == expected else "failed",
                     returncode=rc, ended_at=datetime.now().astimezone().isoformat(),
                     elapsed_seconds=round(time.time() - started, 2),
                     models_found=sorted(actual), metrics_file=str(files[0]) if len(files) == 1 else None)
        save_json(state_path, state)
        print(f"[{index}/{len(jobs)}] {state['status']} {job['id']}，用时 {state['elapsed_seconds']} 秒", flush=True)
    summary = []
    all_results = []
    for job in jobs:
        out = output / job["id"]
        state_path = out / "status.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        summary.append({"job_id": job["id"], "dataset": job["config"]["dataset"],
                        "target": job["config"]["target"], "seed": job["config"]["seed"],
                        "models": " ".join(job["config"]["models"]), "status": state.get("status", "pending"),
                        "elapsed_seconds": state.get("elapsed_seconds", ""), "returncode": state.get("returncode", "")})
        rows, _ = metrics_for(Path(state["run_output"])) if state.get("run_output") else ([], [])
        for row in rows:
            all_results.append({"job_id": job["id"], "dataset": job["config"]["dataset"],
                                "target": job["config"]["target"], "seed": job["config"]["seed"], **row})
    for filename, rows in (("任务状态.csv", summary), ("模型指标.csv", all_results)):
        if rows:
            with (output / filename).open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f"完成 {sum(r['status'] == 'complete' for r in summary)}/{len(summary)} 项，失败 "
          f"{sum(r['status'] == 'failed' for r in summary)} 项；汇总在 {output}", flush=True)


if __name__ == "__main__":
    main()
