"""待批量复现结束后，复制参数、指标和图表并生成独立分析压缩包。"""

import argparse
import csv
import json
import shutil
import statistics
import time
import zipfile
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "teammate_experiments.json"
SOURCE = HERE / "results" / "组员实验复现"
PACKAGE = HERE / "results" / "组员实验复现_汇总包"
ALLOWED = {".json", ".csv", ".png"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def state_for(job):
    path = SOURCE / job["id"] / "status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def finished(jobs):
    states = [state_for(job).get("status") for job in jobs]
    return len(states) == len(jobs) and all(s in {"complete", "failed"} for s in states) and (SOURCE / "任务状态.csv").exists()


def numeric(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def summary_table(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    result = []
    for key, members in sorted(groups.items()):
        own = [float(r["macro_f1"]) for r in members if r["macro_f1"]]
        ref = [float(r["original_macro_f1"]) for r in members if r["original_macro_f1"]]
        delta = [float(r["macro_f1_delta"]) for r in members if r["macro_f1_delta"]]
        result.append({**dict(zip(keys, key)), "count": len(members),
                       "mean_macro_f1": round(statistics.mean(own), 4) if own else "",
                       "mean_original_macro_f1": round(statistics.mean(ref), 4) if ref else "",
                       "mean_delta": round(statistics.mean(delta), 4) if delta else ""})
    return result


def build(jobs, package):
    if package.exists():
        shutil.rmtree(package)
    package.mkdir(parents=True)
    shutil.copy2(MANIFEST, package / MANIFEST.name)
    for name in ("任务状态.csv", "模型指标.csv"):
        shutil.copy2(SOURCE / name, package / name)
    rows = []
    failed = []
    copied = 0
    for job in jobs:
        state = state_for(job)
        job_dir = SOURCE / job["id"]
        target_dir = package / "逐项结果" / job["id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(job_dir / "status.json", target_dir / "status.json")
        if state["status"] != "complete":
            failed.append(job["id"])
        run_out = Path(state["run_output"]) if state.get("run_output") else None
        metric_files = list(run_out.rglob("metrics.csv")) if run_out and run_out.exists() else []
        original = ROOT / job["source_run"]
        original_metrics = {r["model"]: r for r in read_csv(original.parent / "metrics.csv")} if (original.parent / "metrics.csv").exists() else {}
        if len(metric_files) == 1:
            source_dir = metric_files[0].parent
            for file in source_dir.iterdir():
                if file.is_file() and file.suffix.lower() in ALLOWED:
                    shutil.copy2(file, target_dir / file.name)
                    copied += 1
            for row in read_csv(metric_files[0]):
                ref = original_metrics.get(row["model"], {})
                value = numeric(row.get("macro_f1"))
                old = numeric(ref.get("macro_f1"))
                group = job["id"].split("/")[0]
                if group == "ablations":
                    group += "/" + job["id"].split("/")[1]
                rows.append({"job_id": job["id"], "group": group, "dataset": job["config"]["dataset"],
                             "target": job["config"]["target"], "seed": job["config"]["seed"],
                             "model": row["model"], "accuracy": row["accuracy"],
                             "macro_f1": row["macro_f1"], "weighted_f1": row["weighted_f1"],
                             "best_epoch": row["best_epoch"], "elapsed_seconds": row["elapsed_seconds"],
                             "original_accuracy": ref.get("accuracy", ""),
                             "original_macro_f1": ref.get("macro_f1", ""),
                             "macro_f1_delta": round(value - old, 6) if value is not None and old is not None else ""})
    columns = ["job_id", "group", "dataset", "target", "seed", "model", "accuracy", "macro_f1",
               "weighted_f1", "best_epoch", "elapsed_seconds", "original_accuracy",
               "original_macro_f1", "macro_f1_delta"]
    write_csv(package / "复现与组员对比.csv", rows, columns)
    group_rows = summary_table(rows, ["group", "dataset", "target", "model"])
    write_csv(package / "分组均值.csv", group_rows,
              ["group", "dataset", "target", "model", "count", "mean_macro_f1",
               "mean_original_macro_f1", "mean_delta"])
    positive = sum(float(r["macro_f1_delta"]) > 0 for r in rows if r["macro_f1_delta"] != "")
    negative = sum(float(r["macro_f1_delta"]) < 0 for r in rows if r["macro_f1_delta"] != "")
    report = ["# 组员实验本机复现分析", "",
              f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}", "",
              f"- 清单：{len(jobs)} 项，预期 {sum(len(j['config']['models']) for j in jobs)} 个模型。",
              f"- 完成：{len(jobs) - len(failed)} 项；失败：{len(failed)} 项；取得指标：{len(rows)} 条。",
              f"- 与组员结果对照：Macro-F1 较高 {positive} 条，较低 {negative} 条。",
              "- 本机运行设备为 CPU；组员原记录使用 Intel XPU，软件版本也可能不同。指标差异不能单独归因于模型参数。",
              "- 每项的实际参数和版本见 `逐项结果/` 下的 `run.json`；训练曲线、混淆矩阵、分类报告和预测明细一并复制。",
              "- 此副本不包含原始数据、模型权重和 TensorBoard 事件文件；这些保存在原训练结果目录。", "",
              "## 分组平均 Macro-F1", "",
              "| 实验 | 数据集 | 目标 | 模型 | 条数 | 本机 | 组员 | 差值 |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for item in group_rows:
        report.append("| " + " | ".join(str(item[k]) for k in
                      ["group", "dataset", "target", "model", "count", "mean_macro_f1",
                       "mean_original_macro_f1", "mean_delta"]) + " |")
    if failed:
        report += ["", "## 未完成项目", ""] + [f"- `{name}`：查看原始目录中的 `console.log`。" for name in failed]
    report += ["", "## 文件说明", "",
               "- `复现与组员对比.csv`：每个模型的本机指标、组员指标和 Macro-F1 差值。",
               "- `分组均值.csv`：按实验、数据集、目标和模型汇总。",
               "- `任务状态.csv`、`模型指标.csv`：批量脚本的原始汇总。",
               "- `逐项结果/`：各项训练参数、样本划分、指标、曲线、混淆矩阵和预测结果。", ""]
    (package / "分析报告.md").write_text("\n".join(report), encoding="utf-8")
    archive = package.with_suffix(".zip")
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in package.rglob("*"):
            if file.is_file():
                z.write(file, file.relative_to(package.parent))
    print(f"已打包：{archive}；{len(rows)} 条模型指标，{copied} 份逐项文件，失败 {len(failed)} 项。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="等待批量实验全部结束后自动打包")
    parser.add_argument("--poll-seconds", type=int, default=60)
    options = parser.parse_args()
    jobs = json.loads(MANIFEST.read_text(encoding="utf-8"))["jobs"]
    if options.wait:
        while not finished(jobs):
            states = [state_for(job).get("status") for job in jobs]
            print(f"等待实验结束：{states.count('complete')} 完成，{states.count('failed')} 失败，"
                  f"{states.count('running')} 运行中。", flush=True)
            time.sleep(options.poll_seconds)
    elif not finished(jobs):
        parser.error("批量实验尚未结束；可使用 --wait。")
    build(jobs, PACKAGE)


if __name__ == "__main__":
    main()
