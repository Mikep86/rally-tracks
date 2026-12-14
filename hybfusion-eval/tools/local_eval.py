"""
Evaluates the Elasticsearch checkout locally in 10 to 15 minutes: starts it with ./gradlew run, races the "local" config of
track_params.py (a few small datasets, one model, exact kNN) and prints nDCG@10 per dataset and op, compared with a baseline run when
one is given.

Each run is stored as ~/.rally/hybfusion-local/<label>/results.json, with per-query nDCG, so that a later run can use it as
its baseline. A delta's 95% confidence interval comes from a paired bootstrap over the dataset's queries; "*" marks an
interval that excludes 0.

Usage:
    python tools/local_eval.py <label> [--baseline <label|results.json>] [options] [local config args]
    python tools/local_eval.py main --keep-es
    python tools/local_eval.py my-change --baseline main --model strong_trunc --strategies linear_type rrf

Arguments it doesn't know go to the config, "local" unless --config says otherwise (see python tools/track_params.py local --help).
With --config signals it builds the signal cache of tools/fusion_lab.py instead.
Set ESRALLY or pass --esrally when esrally is not on PATH.

Rally imports every module of the track directory, so this one only uses the standard library.
"""

import argparse
import datetime
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

TRACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.expanduser("~/.rally/hybfusion-local")
RALLY_LOG = os.path.expanduser("~/.rally/logs/rally.log")
ES_URL = "http://localhost:9200"
DUMP_PREFIX = "bayesian-eval-dump "
BOOTSTRAP_SAMPLES = 1000


def es_status():
    """The HTTP status of ES_URL, or None when nothing listens."""
    try:
        with urllib.request.urlopen(ES_URL, timeout=3) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return None


def git(checkout, *args):
    return subprocess.run(["git", "-C", checkout, *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state(checkout):
    return {"checkout": checkout, "sha": git(checkout, "rev-parse", "HEAD"), "dirty": bool(git(checkout, "status", "--porcelain"))}


def start_es(checkout, heap, log_path, timeout_s):
    log = open(log_path, "w")
    process = subprocess.Popen(
        ["./gradlew", "run", "-Drun.license_type=trial", "-Dtests.es.xpack.security.enabled=false", f"-Dtests.heap.size={heap}"],
        cwd=checkout,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if es_status() == 200:
            return process
        if process.poll() is not None:
            sys.exit(f"./gradlew run exited with [{process.returncode}] before Elasticsearch started, see [{log_path}]")
        time.sleep(5)
    stop_es(process)
    sys.exit(f"Elasticsearch did not start within [{timeout_s}] seconds, see [{log_path}]")


def stop_es(process):
    """Interrupts ./gradlew run, which stops its cluster; kills whatever still listens on 9200 after a minute."""
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and es_status() is not None:
        time.sleep(2)
    if es_status() is not None:
        # The port was free before this run started the cluster, so the listener is the cluster it started
        pids = subprocess.run(["lsof", "-ti", "tcp:9200", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
        for pid in pids:
            os.kill(int(pid), signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)


def run_race(esrally, params_path, race_log_path):
    """Races the track on localhost:9200 and returns the part of rally.log it wrote."""
    offset = os.path.getsize(RALLY_LOG) if os.path.exists(RALLY_LOG) else 0
    with open(race_log_path, "w") as log:
        returncode = subprocess.run(
            [
                esrally, "race", f"--track-path={TRACK_DIR}", f"--track-params={params_path}", "--pipeline=benchmark-only",
                "--target-hosts=localhost:9200", "--offline", "--kill-running-processes", "--on-error=abort",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=RUNS_DIR,
        ).returncode
    if returncode != 0:
        sys.exit(f"esrally exited with [{returncode}], see [{race_log_path}] and [{RALLY_LOG}]")
    with open(RALLY_LOG, errors="replace") as f:
        f.seek(offset)
        return f.read()


def parse_results(log_text):
    """Mean and per-query nDCG of each dataset and op, from the relevance runner's ndcg dump records."""
    results = []
    for line in log_text.splitlines():
        if DUMP_PREFIX in line and '"kind":"ndcg"' in line:
            record = json.loads(line.split(DUMP_PREFIX, 1)[1])
            n = len(record["query_ids"])
            results.append(
                {
                    **{key: record[key] for key in ("dataset", "op", "strategy", "model", "query_ids")},
                    "queries": n,
                    # the runner's means are over the same per-query values, unrounded
                    "ndcg_10": sum(record["ndcg_10"]) / n if n else 0.0,
                    "ndcg_100": sum(record["ndcg_100"]) / n if n else 0.0,
                    "ndcg_10_per_query": record["ndcg_10"],
                }
            )
    return results


def bootstrap_ci(deltas, rng):
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_SAMPLES))
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def load_baseline(baseline):
    path = baseline if baseline.endswith(".json") else os.path.join(RUNS_DIR, baseline, "results.json")
    if not os.path.exists(path):
        sys.exit(f"Baseline [{path}] not found")
    return json.load(open(path))


def report(run, baseline):
    rng = random.Random(0)
    base = {(r["dataset"], r["op"]): r for r in baseline["results"]} if baseline else {}
    header = f"{'dataset':<12} {'op':<40} {'nDCG@10':>8}"
    if baseline:
        header += f" {'baseline':>8} {'delta':>8}  {'95% CI':<19}"
    print(header)
    print("-" * len(header))
    for r in sorted(run["results"], key=lambda r: (r["dataset"], r["op"])):
        line = f"{r['dataset']:<12} {r['op']:<40} {r['ndcg_10']:>8.4f}"
        b = base.get((r["dataset"], r["op"]))
        if b:
            per_query = dict(zip(b.get("query_ids", []), b.get("ndcg_10_per_query", [])))
            deltas = [v - per_query[q] for q, v in zip(r.get("query_ids", []), r.get("ndcg_10_per_query", [])) if q in per_query]
            line += f" {b['ndcg_10']:>8.4f} {r['ndcg_10'] - b['ndcg_10']:>+8.4f}"
            if deltas:
                low, high = bootstrap_ci(deltas, rng)
                line += f"  [{low:+.4f}, {high:+.4f}]{' *' if low > 0 or high < 0 else ''}"
        elif baseline:
            line += f" {'-':>8}"
        print(line)
    times = run["times"]
    print(f"\nES start {times.get('es_start_s', 0):.0f} s, race {times['race_s']:.0f} s, total {times['total_s']:.0f} s")
    if baseline:
        print(f"Baseline [{baseline['label']}]: ES {baseline['es']['sha'][:12]}{' (dirty)' if baseline['es']['dirty'] else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label", help="Name of this run, stored under ~/.rally/hybfusion-local/<label>")
    parser.add_argument("--baseline", help="Label of an earlier run, or a results.json path, to compare with")
    parser.add_argument("--es-checkout", default=os.path.expanduser("~/Code/elasticsearch"), help="Default: ~/Code/elasticsearch")
    parser.add_argument("--reuse-es", action="store_true", help="Race the cluster already on localhost:9200 instead of starting one")
    parser.add_argument("--keep-es", action="store_true", help="Leave the started cluster running, for a later --reuse-es")
    parser.add_argument("--heap", default="4g", help="Heap of the started cluster. Default: 4g")
    parser.add_argument("--es-start-timeout", type=int, default=900, help="Seconds to wait for the cluster. Default: 900")
    parser.add_argument("--esrally", default=os.environ.get("ESRALLY", "esrally"), help="Default: $ESRALLY, else esrally")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing run with the same label")
    parser.add_argument("--config", default="local", help="track_params.py config to race. Default: local (signals builds the offline cache)")
    args, config_args = parser.parse_known_args()

    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.label):
        sys.exit(f"Label [{args.label}] may only contain letters, digits, '.', '_' and '-'")
    run_dir = os.path.join(RUNS_DIR, args.label)
    if os.path.exists(os.path.join(run_dir, "results.json")) and not args.force:
        sys.exit(f"Run [{args.label}] exists, pass --force to overwrite it")
    baseline = load_baseline(args.baseline) if args.baseline else None
    os.makedirs(run_dir, exist_ok=True)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from track_params import track_params  # noqa: PLC0415

    params = track_params([args.config, *config_args])
    params_path = os.path.join(run_dir, "params.json")
    json.dump(params, open(params_path, "w"), indent=2)

    started = time.monotonic()
    times = {}
    process = None
    if args.reuse_es:
        if es_status() != 200:
            sys.exit(f"--reuse-es, but nothing healthy answers on {ES_URL}")
    else:
        if es_status() is not None:
            sys.exit(f"Something already listens on {ES_URL}; stop it or pass --reuse-es")
        print(f"Starting Elasticsearch from [{args.es_checkout}] ...", flush=True)
        process = start_es(args.es_checkout, args.heap, os.path.join(run_dir, "es.log"), args.es_start_timeout)
        times["es_start_s"] = time.monotonic() - started
    es = git_state(args.es_checkout)
    with urllib.request.urlopen(ES_URL, timeout=10) as response:
        es["build_hash"] = json.load(response)["version"]["build_hash"]

    try:
        print(f"Racing {', '.join(params['datasets'])} with {len(params['relevance_ops'])} ops ...", flush=True)
        race_started = time.monotonic()
        log_text = run_race(args.esrally, params_path, os.path.join(run_dir, "race.log"))
        times["race_s"] = time.monotonic() - race_started
    finally:
        if process and not args.keep_es:
            stop_es(process)
    times["total_s"] = time.monotonic() - started

    results = parse_results(log_text)
    if not results:
        sys.exit(f"No relevance results in [{RALLY_LOG}] for this race")
    run = {
        "label": args.label,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "es": es,
        "track": git_state(TRACK_DIR),
        "params": params,
        "times": times,
        "results": results,
    }
    json.dump(run, open(os.path.join(run_dir, "results.json"), "w"), indent=1)
    report(run, baseline)
    if process and args.keep_es:
        print(f"Elasticsearch is still running (pid group {process.pid}); reuse it with --reuse-es")


if __name__ == "__main__":
    main()
