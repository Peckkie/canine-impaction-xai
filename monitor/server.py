"""Local training monitor.

Serves a dashboard on this computer and pulls run status from the training
machine over SSH (key-based, no password). Nothing is installed on the
training machine.

Usage:
    python monitor/server.py --host user@address [--remote-dir ~/canine-impaction-xai] [--port 8765]
"""
import argparse
import csv
import io
import json
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
MARK = "@@@SECTION "
# One round trip: GPU state, per-run results, pooled summary and log tails.
# The pooled summary is refreshed on the remote side when results are newer.
REMOTE = r"""
cd {dir} || exit 3
echo "{mark}gpu"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
echo "{mark}results"; cat {runs}/results.csv 2>/dev/null
echo "{mark}summary"; cat {runs}/summary.csv 2>/dev/null
for f in logs/*.log; do case "$f" in *env_setup*|*summarize*) continue;; esac
  echo "{mark}log $f"; grep -v -i -E "warn|scaler =|^$" "$f" | tail -n 400; done
if [ {runs}/results.csv -nt {runs}/summary.csv ] && ! pgrep -f "src/{summarizer}" >/dev/null; then
  (source ~/miniconda3/etc/profile.d/conda.sh && conda activate canine && nohup python src/{summarizer} --out {runs} > logs/summarize.log 2>&1 &) >/dev/null 2>&1
fi
"""
HEADER = re.compile(r"^(\S+)\s+model=(\S+) task=(\S+)\s+n=(\d+)")


def num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def fetch(host, remote_dir, runs):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR", host,
           REMOTE.format(dir=remote_dir, mark=MARK, runs=runs,
                         summarizer="summarize_holdout.py" if "holdout" in runs else "summarize.py")]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if out.returncode != 0 and MARK not in out.stdout:
        raise RuntimeError((out.stderr.strip().splitlines() or ["ssh failed"])[-1])
    sections, name = {}, None
    for line in out.stdout.splitlines():
        if line.startswith(MARK):
            name = line[len(MARK):]
            sections[name] = []
        elif name:
            sections[name].append(line)
    return sections


def build(sections, reference, runs):
    gpus = []
    for line in sections.get("gpu", []):
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5:
            gpus.append({"index": int(p[0]), "name": p[1], "mem_used": int(p[2]), "mem_total": int(p[3]), "util": int(p[4])})

    exps, order = {}, []
    for row in csv.DictReader(io.StringIO("\n".join(sections.get("results", [])))):
        key = row["experiment"] + ("|" + row["variant"] if row.get("variant") else "")
        if key not in exps:
            exps[key] = {"key": key, "experiment": row["experiment"], "variant": row.get("variant", ""),
                         "model": row["model"], "task": row["task"], "img": row["img"], "cells": {},
                         "expected": 5 if row["model"].endswith("probe") else 15, "pooled": None}
            order.append(key)
        exps[key]["cells"]["%s-%s" % (row["seed"], row["fold"])] = {
            "auroc": num(row["auroc"]), "bal_acc": num(row["balanced_accuracy"]), "macro_f1": num(row["macro_f1"]),
            "epoch": num(row["best_epoch"]), "seconds": num(row["seconds"]),
            "val_macro_f1": num(row.get("val_macro_f1")), "val_bal_acc": num(row.get("val_balanced_accuracy"))}
    for row in csv.DictReader(io.StringIO("\n".join(sections.get("summary", [])))):
        key = row["experiment"] + ("|" + row["variant"] if row.get("variant") else "")
        if key in exps and num(row.get("seeds_complete")):
            exps[key]["pooled"] = {k: num(v) for k, v in row.items() if num(v) is not None}
    for e in exps.values():
        metric = "macro_f1" if "holdout" in runs else "auroc"
        vals = [c[metric] for c in e["cells"].values() if c[metric] is not None]
        e["runs"] = len(e["cells"])
        e["fold_mean"] = sum(vals) / len(vals) if vals else None

    jobs = []
    for name, lines in sections.items():
        if not name.startswith("log "):
            continue
        if ("holdout" in runs) != ("holdout" in name):
            continue
        head = None
        for line in lines:
            m = HEADER.match(line)
            if m:
                head = {"experiment": m.group(1), "model": m.group(2), "task": m.group(3), "n": int(m.group(4))}
        finished = any(l.strip().endswith("_DONE") for l in lines[-3:])
        failed = any("Traceback" in l or "Error" in l for l in lines[-15:])
        job = {"log": name[4:], "current": head, "finished": finished, "failed": failed and not finished,
               "tail": lines[-8:]}
        if head and not finished:  # the unfinished entry of this experiment and model is the one running
            match = [k for k in order if exps[k]["experiment"] == head["experiment"] and exps[k]["model"] == head["model"]
                     and exps[k]["runs"] < exps[k]["expected"]]
            job["running_key"] = match[-1] if match else None
        jobs.append(job)
    return {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "error": None, "gpus": gpus, "jobs": jobs,
            "experiments": [exps[k] for k in order], "reference": reference,
            "mode": "holdout" if "holdout" in runs else "cv", "runs_dir": runs}


class State:
    def __init__(self, host, remote_dir, interval, reference, runs):
        self.host, self.remote_dir, self.interval, self.reference, self.runs = host, remote_dir, interval, reference, runs
        self.data = {"updated": None, "error": "ยังไม่ได้ดึงข้อมูลครั้งแรก", "gpus": [], "jobs": [], "experiments": [],
                     "reference": reference, "mode": "holdout" if "holdout" in runs else "cv", "runs_dir": runs}
        self.lock = threading.Lock()

    def loop(self):
        while True:
            try:
                data = build(fetch(self.host, self.remote_dir, self.runs), self.reference, self.runs)
            except Exception as exc:  # keep the last good data and show why it is stale
                with self.lock:
                    data = dict(self.data, error=str(exc), error_at=time.strftime("%H:%M:%S"))
            with self.lock:
                self.data = data
            time.sleep(self.interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="SSH target of the training machine, user@address")
    ap.add_argument("--remote-dir", default="~/canine-impaction-xai")
    ap.add_argument("--runs", default="runs_holdout", help="results folder on the training machine (runs = old CV protocol)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--interval", type=int, default=15, help="seconds between refreshes")
    args = ap.parse_args()
    reference = json.loads((HERE / "reference.json").read_text(encoding="utf-8"))
    state = State(args.host, args.remote_dir, args.interval, reference, args.runs)
    threading.Thread(target=state.loop, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/status"):
                with state.lock:
                    body = json.dumps(state.data, ensure_ascii=False).encode("utf-8")
                ctype = "application/json; charset=utf-8"
            elif self.path in ("/", "/index.html"):
                body = (HERE / "index.html").read_bytes()
                ctype = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print("Monitor on http://localhost:%d  (source: %s:%s)" % (args.port, args.host, args.remote_dir), flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
