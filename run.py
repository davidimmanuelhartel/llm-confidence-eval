"""Summarize saved confidence scores or reproduce the multiple-choice benchmark."""

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
KEY_VARIABLES = {
    "jev": "TYPESAFE_API_KEY", "openai": "OPENAI_API_KEY",
    "decisions": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY",
    "openrouter-decisions": "OPENROUTER_API_KEY",
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list("ABCD")},
                   "confidence": {"type": "number"}},
    "required": ["answer", "confidence"], "additionalProperties": False,
}


class APIRequestError(RuntimeError):
    """A transport, authentication, quota, or provider failure."""


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_dataset():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dataset checksum changed: {name}")
    questions = read_jsonl(ROOT / "data/questions.jsonl")
    keys = {r["id"]: r["correct_option"] for r in read_jsonl(ROOT / "data/answer_key.jsonl")}
    return manifest, questions, keys


def fingerprint(model, experiment, manifest):
    protocol = {k: v for k, v in experiment.items() if k != "models"}
    payload = {"protocol": protocol, "model": model, "schema": ANSWER_SCHEMA,
               "dataset_sha256": manifest["sha256"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_local_keys():
    for path in (ROOT / "api-keys.local", ROOT / ".env.local"):
        if path.exists():
            for line in path.read_text().splitlines():
                name, separator, value = line.strip().partition("=")
                if separator and name in KEY_VARIABLES.values() and not os.getenv(name):
                    os.environ[name] = value.strip().strip('\"').strip("'")


def post_json(url, api_key, payload, *, key_header="Authorization", timeout=120, extra_headers=None):
    authorization = f"Bearer {api_key}" if key_header == "Authorization" else api_key
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={key_header: authorization, "Content-Type": "application/json",
                 **(extra_headers or {})}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read(1000).decode(errors="replace").replace(api_key, "[REDACTED]")
            try:
                detail = json.loads(message).get("error", {})
            except (ValueError, AttributeError):
                detail = {}
            quota = isinstance(detail, dict) and (
                detail.get("type") == "insufficient_quota" or detail.get("code") in {
                    "credit_balance_exhausted", "organization_usage_limit_exceeded",
                    "organization_spend_limit_exceeded", "project_spend_limit_exceeded"})
            if error.code not in {429, 500, 502, 503, 504, 529} or quota or attempt == 2:
                raise APIRequestError(f"HTTP {error.code}: {message}") from error
        except (urllib.error.URLError, TimeoutError, http.client.RemoteDisconnected, ConnectionError) as error:
            if attempt == 2:
                raise APIRequestError(f"Network error: {error}") from error
        time.sleep(2 ** attempt)


def call_model(model, question, api_key, experiment):
    provider, name = model["provider"], model["model"]
    settings = model.get("settings", {})
    instruction = experiment["generative_instructions"]
    prompt = "\n".join([question["question"], *(f"{k}. {question['options'][k]}" for k in "ABCD")])
    format_spec = {"type": "json_schema", "name": "answer_and_confidence",
                   "strict": True, "schema": ANSWER_SCHEMA}
    if provider in {"jev", "openrouter-decisions"}:
        payload = {"model": name, "state": question["question"], "questions": {"answer": {
            "type": "choice", "instructions": experiment["decision_instructions"],
            "criteria": {k: question["options"][k] for k in "ABCD"}}}}
        url = ("https://api.typesafe.ai/v1/systemone" if provider == "jev"
               else "https://openrouter.ai/api/alpha/decisions")
        raw = post_json(url, api_key, payload)
    elif provider == "decisions":
        payload = {"model": name, "input": question["question"], "questions": [{
            "type": "choice", "name": "answer", "instructions": experiment["decision_instructions"],
            "choices": [{"value": k, "description": question["options"][k]} for k in "ABCD"]}]}
        raw = post_json("https://api.openai.com/v1/decisions", api_key, payload)
    elif provider == "openai":
        payload = {"model": name, "instructions": instruction, "input": prompt,
                   "text": {"format": format_spec}}
        raw = post_json("https://api.openai.com/v1/responses", api_key, payload)
    elif provider == "gemini":
        payload = {"systemInstruction": {"parts": [{"text": instruction}]},
                   "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": ANSWER_SCHEMA}}
        raw = post_json(f"https://generativelanguage.googleapis.com/v1beta/models/{quote(name, safe='-._')}:generateContent",
                        api_key, payload, key_header="x-goog-api-key")
    elif provider == "anthropic":
        payload = {"model": name, "max_tokens": settings["max_tokens"], "system": instruction,
                   "messages": [{"role": "user", "content": prompt}],
                   "thinking": {"type": settings["thinking"]},
                   "output_config": {"effort": settings["effort"],
                                     "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}}
        raw = post_json("https://api.anthropic.com/v1/messages", api_key, payload,
                        key_header="x-api-key", timeout=900,
                        extra_headers={"anthropic-version": settings["api_version"]})
    elif provider == "openrouter":
        payload = {"model": name, "messages": [{"role": "system", "content": instruction},
                    {"role": "user", "content": prompt}], "response_format": {
                        "type": "json_schema", "json_schema": {
                            "name": "answer_and_confidence", "strict": True, "schema": ANSWER_SCHEMA}},
                   "provider": settings["provider"], "max_tokens": settings["max_tokens"]}
        if "reasoning" in settings:
            payload["reasoning"] = settings["reasoning"]
        raw = post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload,
                        timeout=settings["timeout"])
    else:
        raise ValueError(f"Unknown provider: {provider}")
    if raw.get("error"):
        raise APIRequestError(f"Provider error: {raw['error']}")

    probabilities, provider_confidence = None, None
    if provider in {"jev", "decisions", "openrouter-decisions"}:
        answer = raw["answers"][0] if provider == "decisions" else raw["answers"]["answer"]
        probabilities = answer["probabilities"]
        if provider == "decisions":
            probabilities = {p["value"]: p["probability"] for p in probabilities}
        if not isinstance(probabilities, dict) or set(probabilities) != set("ABCD") or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
                or not 0 <= p <= 1 for p in probabilities.values()):
            raise ValueError("Expected four valid choice probabilities")
        # Jev returns rounded probabilities; preserve them without renormalizing.
        if provider == "openrouter-decisions" and not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-3):
            raise ValueError("Choice probabilities do not sum to one")
        result = {"answer": answer["choice"], "confidence": probabilities[answer["choice"]]}
        provider_confidence = answer.get("confidence")
    else:
        if provider == "openai":
            texts = [c["text"] for item in raw.get("output", []) for c in item.get("content", [])
                     if c.get("type") == "output_text"]
        elif provider == "gemini":
            texts = [p["text"] for p in raw["candidates"][0]["content"]["parts"] if "text" in p]
        elif provider == "anthropic":
            if raw.get("stop_reason") != "end_turn" or (raw.get("stop_details") or {}).get("type") == "refusal":
                raise ValueError("Claude response incomplete or refused")
            texts = [b["text"] for b in raw.get("content", []) if b.get("type") == "text"]
        else:
            choice = raw["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError(f"OpenRouter response incomplete: {choice.get('finish_reason')}")
            texts = [choice["message"]["content"]]
        result = json.loads("".join(texts))
    validate_result(result)
    return {"answer": result["answer"], "confidence": result["confidence"],
            "confidence_source": "selected_choice_probability" if probabilities else "verbal_probability",
            "probabilities": probabilities, "provider_confidence": provider_confidence,
            "model_returned": raw.get("modelVersion") if provider == "gemini" else raw.get("model"),
            "usage": raw.get("usageMetadata") if provider == "gemini" else raw.get("usage"),
            "raw_response": raw}


def validate_result(result):
    if result["answer"] not in ("A", "B", "C", "D"):
        raise ValueError("Answer must be A, B, C, or D")
    p = result["confidence"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Confidence must be a finite number from 0 to 1")


def load_results(path, model, signature, keys):
    latest = {}
    for row in read_jsonl(path) if path.exists() else []:
        if (row.get("benchmark_sha256") != signature or row.get("provider") != model["provider"]
                or row.get("model_requested") != model["model"]):
            raise ValueError(f"Saved settings differ: {path}. Choose a new --output directory.")
        qid = row["question_id"]
        if qid not in keys or row.get("correct_option") != keys[qid] or row.get("status") not in {"ok", "error"}:
            raise ValueError(f"Invalid saved result: {path}/{qid}")
        if row["status"] == "ok":
            validate_result(row)
            if row.get("correct") != (row["answer"] == keys[qid]):
                raise ValueError(f"Incorrect saved grade: {path}/{qid}")
        latest[qid] = row
    return latest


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


def summarize(output, models, experiment, manifest, keys):
    saved = []
    for model in models:
        path = output / f"{model['id']}.jsonl"
        if path.exists():
            rows = load_results(path, model, fingerprint(model, experiment, manifest), keys)
            saved.append((model, {qid: r for qid, r in rows.items() if r["status"] == "ok"}))
    if not saved:
        print(f"No saved results in {output}")
        return
    common = set.intersection(*(set(rows) for _, rows in saved))
    print(f"\n{len(saved)} models; {len(common):,} shared, successfully answered questions.")
    print(f"{'Model':<25} {'Answered':>10} {'Accuracy':>10} {'Confidence':>11} {'Gap (pp)':>10} {'Brier':>8}")
    for model, rows in saved:
        if common:
            accuracy = sum(rows[q]['correct'] for q in common) / len(common)
            confidence = sum(rows[q]['confidence'] for q in common) / len(common)
            brier = sum((rows[q]['confidence'] - rows[q]['correct']) ** 2 for q in common) / len(common)
            values = f"{accuracy:>9.1%} {confidence:>10.1%} {(confidence-accuracy)*100:>+10.1f} {brier:>8.3f}"
        else:
            values = "         —           —          —        —"
        print(f"{model['name']:<25} {len(rows):>5}/{len(keys):<4} {values}")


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
