"""Run a list of shell commands with limited parallelism (meant to run inside a byobu session).

Each non-empty line of the job file is "<name> <command ...>". Jobs whose log already ends
with "[exit 0]" are skipped (checked again right before launch), so a queue can be restarted
after an interruption and two queues can share one job list.
GPUs are handed out round-robin through CUDA_VISIBLE_DEVICES.

Usage: python scripts/run_queue.py jobs/ablations.txt --parallel 6 --gpus 0 1
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def done(log):
    return log.exists() and log.read_text().rstrip().endswith("[exit 0]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobfile")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--gpus", nargs="+", default=["0"])
    args = ap.parse_args()

    jobs = []
    for line in Path(args.jobfile).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, cmd = line.split(maxsplit=1)
            jobs.append((name, cmd))
    log_dir = REPO / "logs" / "queue"
    log_dir.mkdir(parents=True, exist_ok=True)

    running, k = [], 0
    pending = [(n, c) for n, c in jobs if not done(log_dir / f"{n}.log")]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done", flush=True)
    while pending or running:
        for p, name, fh in list(running):
            if p.poll() is not None:
                fh.write(f"\n[exit {p.returncode}]\n")
                fh.close()
                running.remove((p, name, fh))
                print(f"{time.strftime('%H:%M:%S')} finished {name} (exit {p.returncode})", flush=True)
        while pending and len(running) < args.parallel:
            name, cmd = pending.pop(0)
            if done(log_dir / f"{name}.log"):      # another queue may have run it meanwhile
                continue
            gpu = args.gpus[k % len(args.gpus)]
            k += 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       PYTHONUNBUFFERED="1")
            fh = open(log_dir / f"{name}.log", "w")
            fh.write(f"[{time.strftime('%c')}] gpu {gpu}: {cmd}\n")
            fh.flush()
            p = subprocess.Popen(["nice", "-n", "10"] + shlex.split(cmd), cwd=REPO, env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
            running.append((p, name, fh))
            print(f"{time.strftime('%H:%M:%S')} started {name} on gpu {gpu}", flush=True)
        time.sleep(5)
    print("queue done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
