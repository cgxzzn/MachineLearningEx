"""后台续跑组员实验，结束后自动重试失败项并打包。"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STATUS = RESULTS / "组员实验复现_流水线状态.json"
LOG = RESULTS / "组员实验复现_流水线.log"
MANIFEST = HERE / "teammate_experiments.json"
SOURCE = RESULTS / "组员实验复现"


def write_status(**values):
    payload = {**values, "updated_at": datetime.now().astimezone().isoformat()}
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATUS)


def failed_count(jobs):
    count = 0
    for job in jobs:
        path = SOURCE / job["id"] / "status.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("status") == "failed":
            count += 1
    return count


def run(cmd, log):
    log.write("\n>>> " + " ".join(cmd) + "\n")
    log.flush()
    return subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(MANIFEST.read_text(encoding="utf-8"))["jobs"]
    with LOG.open("a", encoding="utf-8") as log:
        for attempt in range(1, 4):
            write_status(stage="training", attempt=attempt)
            args = [sys.executable, "-u", str(HERE / "reproduce_teammate.py")]
            if attempt > 1:
                args.append("--retry-failed")
            rc = run(args, log)
            if rc == 0 and (SOURCE / "任务状态.csv").exists():
                break
        else:
            write_status(stage="error", reason="批量脚本连续三次异常退出；见流水线日志。")
            return 1
        if failed_count(jobs):
            write_status(stage="retrying_failed", failed=failed_count(jobs))
            run([sys.executable, "-u", str(HERE / "reproduce_teammate.py"), "--retry-failed"], log)
        write_status(stage="packaging", failed=failed_count(jobs))
        rc = run([sys.executable, "-u", str(HERE / "package_teammate_results.py")], log)
        if rc:
            write_status(stage="error", reason="打包失败；见流水线日志。", returncode=rc)
            return rc
        write_status(stage="complete", failed=failed_count(jobs),
                     archive=str(RESULTS / "组员实验复现_汇总包.zip"))
        return 0


if __name__ == "__main__":
    sys.exit(main())
