"""Summarize saved confidence scores or reproduce the multiple-choice benchmark."""

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time

from src.datasets import ROOT, load_dataset
from src.evaluation import fingerprint, load_results, summarize
from src.inference import APIRequestError, KEY_VARIABLES, call_model, validate_result


def load_local_keys():
    for path in (ROOT / "api-keys.local", ROOT / ".env.local"):
        if path.exists():
            for line in path.read_text().splitlines():
                name, separator, value = line.strip().partition("=")
                if separator and name in KEY_VARIABLES.values() and not os.getenv(name):
                    os.environ[name] = value.strip().strip('\"').strip("'")


def save_results(path, latest, order):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for qid in order:
            if qid in latest:
                handle.write(json.dumps(latest[qid], ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_model(path, model, experiment, signature, questions, keys, order, count, concurrency, stop):
    """Append each completed request, then compact to one row per question."""
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is writing {path}") from error
        latest = load_results(path, model, signature, keys)
        pending = [qid for qid in order[:count] if latest.get(qid, {}).get("status") != "ok"]
        if not pending:
            save_results(path, latest, order)
            print(f"{model['name']}: {count}/{count} already saved")
            return 0
        api_key = os.environ[KEY_VARIABLES[model["provider"]]]

        def request(qid):
            start = time.monotonic()
            row = {"question_id": qid, "provider": model["provider"], "model_requested": model["model"],
                   "correct_option": keys[qid], "benchmark_sha256": signature,
                   "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            fatal = None
            try:
                response = call_model(model, questions[qid], api_key, experiment)
                validate_result(response)
                row.update(response, status="ok", correct=response["answer"] == keys[qid])
            except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
                message = str(error).replace(api_key, "[REDACTED]")
                row.update(status="error", error=message)
                if isinstance(error, APIRequestError):
                    fatal = message
            row["latency_ms"] = round((time.monotonic() - start) * 1000)
            return row, fatal

        failure = None
        completed = count - len(pending)
        tasks = iter(pending)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                active = set()
                while True:
                    while not stop.is_set() and failure is None and len(active) < concurrency:
                        qid = next(tasks, None)
                        if qid is None:
                            break
                        active.add(executor.submit(request, qid))
                    if not active:
                        break
                    done, _ = concurrent.futures.wait(active, timeout=.25,
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        row, fatal = future.result()
                        with path.open("a") as handle:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        latest[row["question_id"]] = row
                        active.remove(future)
                        failure = failure or fatal
                        completed += 1
                        print(f"{model['id']} {completed}/{count} {row['question_id']} {row['status']}", flush=True)
        finally:
            save_results(path, latest, order)
        if failure:
            raise APIRequestError(f"Stopped; in-flight results saved. {failure}")
        return sum(latest.get(qid, {}).get("status") != "ok" for qid in order[:count])


def main(argv=None):
    experiment = json.loads((ROOT / "models.json").read_text())
    models = {m["id"]: m for m in experiment["models"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", choices=["all", *models], help="Models to reproduce; default: summarize saved results")
    parser.add_argument("--output", type=Path, help="Results folder (default: results for summaries, reproduced for new requests)")
    parser.add_argument("--count", type=int, help="First N questions in the fixed order (default: all)")
    parser.add_argument("--concurrency", type=int, default=4, help="Requests in flight per model (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Show pending requests without contacting APIs")
    parser.add_argument("--list", action="store_true", help="List available model IDs")
    args = parser.parse_args(argv)
    try:
        if args.list:
            for slug, model in models.items():
                print(f"{slug:<25} {model['provider']}:{model['model']}")
            return 0
        manifest, question_list, keys = load_dataset()
        output = args.output or ROOT / ("reproduced" if args.model else "results")
        if not args.model:
            if args.count is not None or args.dry_run:
                raise ValueError("--count and --dry-run require --model")
            summarize(output, list(models.values()), experiment, manifest, keys)
            return 0
        if output.resolve() == (ROOT / "results").resolve():
            raise ValueError("Choose a different --output to preserve the published results.")
        count = len(question_list) if args.count is None else args.count
        if not 1 <= count <= len(question_list) or args.concurrency < 1:
            raise ValueError(f"--count must be 1–{len(question_list)}; --concurrency must be positive")
        selected = list(models.values()) if "all" in args.model else [models[k] for k in dict.fromkeys(args.model)]
        questions = {q["id"]: q for q in question_list}
        order = [q["id"] for q in random.Random(experiment["seed"]).sample(question_list, len(question_list))]
        pending_models = []
        for model in selected:
            signature = fingerprint(model, experiment, manifest)
            rows = load_results(output / f"{model['id']}.jsonl", model, signature, keys)
            pending = sum(rows.get(qid, {}).get("status") != "ok" for qid in order[:count])
            print(f"{model['name']}: {pending:,} pending requests")
            if pending:
                pending_models.append(model)
        if args.dry_run:
            return 0
        load_local_keys()
        for model in pending_models:
            variable = KEY_VARIABLES[model["provider"]]
            if not os.getenv(variable):
                raise ValueError(f"Set {variable} in api-keys.local or your environment")
        output.mkdir(parents=True, exist_ok=True)
        stop = threading.Event()
        def interrupt(signum, frame):
            stop.set()
            print("Stopping after in-flight requests are saved…", flush=True)
        previous = signal.signal(signal.SIGINT, interrupt)
        remaining = 0
        try:
            for model in selected:
                if stop.is_set():
                    break
                remaining += run_model(output / f"{model['id']}.jsonl", model, experiment,
                    fingerprint(model, experiment, manifest), questions, keys, order, count, args.concurrency, stop)
        finally:
            signal.signal(signal.SIGINT, previous)
        summarize(output, selected, experiment, manifest, keys)
        return 1 if remaining or stop.is_set() else 0
    except (ValueError, OSError, KeyError, APIRequestError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
