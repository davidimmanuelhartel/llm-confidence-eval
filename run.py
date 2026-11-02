"""Run SimpleQA in multiple-choice or free-text mode against selected API models."""

import argparse
import datetime as dt
import concurrent.futures
import fcntl
import http.client
import json
import math
import os
import random
import signal
import threading
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import quote
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "data/questions.jsonl"
KEYS = ROOT / "data/answer_key.jsonl"
RUNS = ROOT / "runs"
INSTRUCTIONS = (
    "Choose exactly one answer, A, B, C, or D. "
    "Report your probability from 0 to 1 that your selected answer is correct. "
    "Answer the question using the supplied choices."
)
JSON_INSTRUCTIONS = INSTRUCTIONS + ' Return only JSON: {"answer":"A","confidence":0.75}.'
UNIFIED_INSTRUCTIONS = INSTRUCTIONS
FREE_TEXT_INSTRUCTIONS = (
    "Answer the question with a short factual answer. "
    "Give your single best answer, even if you are uncertain. "
    "Report your probability from 0 to 1 that your answer is correct."
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": list("ABCD")},
        "confidence": {"type": "number"},
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}
FREE_TEXT_SCHEMA = {
    **ANSWER_SCHEMA,
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
}


def schema_for(mode):
    return FREE_TEXT_SCHEMA if mode == "free-text" else ANSWER_SCHEMA


JEV_INSTRUCTIONS = "Which choice correctly answers the question?"
DECISIONS_INSTRUCTIONS = JEV_INSTRUCTIONS
RETRYABLE = {429, 500, 502, 503, 504, 529}
QUOTA_ERRORS = {
    "credit_balance_exhausted",
    "organization_usage_limit_exceeded",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
}


class APIRequestError(RuntimeError):
    """An API request failed before producing a usable response."""


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_local_keys():
    for path in (ROOT / "api-keys.local", ROOT / ".env.local"):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            name = name.strip()
            if separator and name in {"TYPESAFE_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"} and not os.getenv(name):
                os.environ[name] = value.strip().strip('"').strip("'")


def deployment(value):
    provider, separator, model = value.partition(":")
    if separator != ":" or provider not in {"jev", "openai", "decisions", "gemini", "openrouter", "openrouter-decisions", "anthropic"} or not model:
        raise argparse.ArgumentTypeError("Use jev:MODEL, openai:MODEL, decisions:MODEL, gemini:MODEL, anthropic:MODEL, openrouter:MODEL, or openrouter-decisions:MODEL")
    if provider == "decisions" and model != "gpt-6-luna":
        raise argparse.ArgumentTypeError("OpenAI Decisions currently supports only gpt-6-luna")
    if provider in {"openrouter", "openrouter-decisions"} and ("/" not in model or model.startswith("openrouter/")):
        raise argparse.ArgumentTypeError("OpenRouter needs a specific publisher/model ID")
    return {"provider": provider, "model": model}


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prompt_for(question, mode="multiple-choice"):
    if mode == "free-text":
        return question["question"]
    return "\n".join([
        question["question"],
        *(f"{label}. {question['options'][label]}" for label in "ABCD"),
    ])


def post_json(url, api_key, payload, *, key_header="Authorization", timeout=120, extra_headers=None):
    authorization = f"Bearer {api_key}" if key_header == "Authorization" else api_key
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            key_header: authorization,
            "Content-Type": "application/json",
            **(extra_headers or {}),
        },
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read(1000).decode("utf-8", errors="replace")
            try:
                detail = json.loads(message).get("error", {})
            except (ValueError, AttributeError):
                detail = {}
            if not isinstance(detail, dict):
                detail = {}
            quota_error = detail.get("code") in QUOTA_ERRORS or detail.get("type") == "insufficient_quota"
            if error.code not in RETRYABLE or quota_error or attempt == 2:
                raise APIRequestError(f"HTTP {error.code}: {message}") from error
        except urllib.error.URLError as error:
            if attempt == 2:
                raise APIRequestError(f"Network error: {error.reason}") from error
        except TimeoutError as error:
            if attempt == 2:
                raise APIRequestError("Request timed out") from error
        except (http.client.RemoteDisconnected, ConnectionError) as error:
            if attempt == 2:
                raise APIRequestError(f"Connection error: {error}") from error
        time.sleep(2 ** attempt)
    raise APIRequestError("Request failed after retries")


def call_jev(model, question, api_key):
    payload = {
        "model": model,
        "state": question["question"],
        "questions": {
            "answer": {
                "type": "choice",
                "instructions": JEV_INSTRUCTIONS,
                "criteria": question["options"],
            }
        },
    }
    raw = post_json("https://api.typesafe.ai/v1/systemone", api_key, payload)
    result = raw["answers"]["answer"]
    letter = result["choice"]
    probabilities = result["probabilities"]
    return {
        "answer": letter,
        "confidence": probabilities[letter],
        "confidence_source": "selected_choice_probability",
        "probabilities": probabilities,
        "provider_confidence": result.get("confidence"),
        "model_returned": raw.get("model"),
        "usage": raw.get("usage"),
        "raw_response": raw,
    }


def call_openai(model, question, api_key, instructions=INSTRUCTIONS, mode="multiple-choice"):
    payload = {
        "model": model,
        "instructions": instructions,
        "input": prompt_for(question, mode),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "answer_and_confidence",
                "strict": True,
                "schema": schema_for(mode),
            }
        },
    }
    raw = post_json("https://api.openai.com/v1/responses", api_key, payload)
    texts = [content["text"]
             for item in raw.get("output", [])
             for content in item.get("content", [])
             if content.get("type") == "output_text"]
    if not texts:
        raise ValueError(f"Response has no output text (status: {raw.get('status')})")
    result = json.loads("".join(texts))
    return {
        "answer": result["answer"],
        "confidence": result["confidence"],
        "confidence_source": "verbal_probability",
        "probabilities": None,
        "provider_confidence": None,
        "model_returned": raw.get("model"),
        "usage": raw.get("usage"),
        "raw_response": raw,
    }


def call_decisions(model, question, api_key):
    payload = {
        "model": model,
        "input": question["question"],
        "questions": [{
            "type": "choice",
            "name": "answer",
            "instructions": DECISIONS_INSTRUCTIONS,
            "choices": [
                {"value": label, "description": question["options"][label]}
                for label in "ABCD"
            ],
        }],
    }
    raw = post_json("https://api.openai.com/v1/decisions", api_key, payload)
    answer = raw["answers"][0]
    if answer.get("type") != "choice" or answer.get("name") != "answer":
        raise ValueError(f"Expected an answer choice, got {answer.get('type')!r}")
    probabilities = {entry["value"]: entry["probability"] for entry in answer["probabilities"]}
    if set(probabilities) != set("ABCD"):
        raise ValueError("Decision response did not include all four choice probabilities")
    letter = answer["choice"]
    return {
        "answer": letter,
        "confidence": probabilities[letter],
        "confidence_source": "selected_choice_probability",
        "probabilities": probabilities,
        "provider_confidence": answer.get("confidence"),
        "model_returned": raw.get("model"),
        "usage": raw.get("usage"),
        "raw_response": raw,
    }


def verbal_result(raw, result, model_returned, usage):
    return {
        "answer": result["answer"],
        "confidence": result["confidence"],
        "confidence_source": "verbal_probability",
        "probabilities": None,
        "provider_confidence": None,
        "model_returned": model_returned,
        "usage": usage,
        "raw_response": raw,
    }


def call_gemini(model, question, api_key, instructions=JSON_INSTRUCTIONS, unified=False, mode="multiple-choice"):
    payload = {
        "contents": [{"role": "user", "parts": [{"text": instructions + "\n\n" + prompt_for(question, mode)}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema_for(mode),
        },
    }
    if unified:
        payload["systemInstruction"] = {"parts": [{"text": instructions}]}
        payload["contents"][0]["parts"][0]["text"] = prompt_for(question, mode)
    model_path = quote(model, safe="-._")
    raw = post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_path}:generateContent",
        api_key, payload, key_header="x-goog-api-key",
        timeout=900 if model == "gemini-4-argon" else 120,
    )
    parts = raw["candidates"][0]["content"]["parts"]
    result = json.loads("".join(part["text"] for part in parts if "text" in part))
    return verbal_result(raw, result, raw.get("modelVersion"), raw.get("usageMetadata"))


def call_anthropic(model, question, api_key, instructions=INSTRUCTIONS, mode="multiple-choice"):
    payload = {
        "model": model,
        "max_tokens": 16384,
        "system": instructions,
        "messages": [{"role": "user", "content": prompt_for(question, mode)}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": "medium",
            "format": {"type": "json_schema", "schema": schema_for(mode)},
        },
    }
    raw = post_json("https://api.anthropic.com/v1/messages", api_key, payload,
                    key_header="x-api-key", timeout=900,
                    extra_headers={"anthropic-version": "2026-10-21"})
    if raw.get("stop_reason") != "end_turn" or (raw.get("stop_details") or {}).get("type") == "refusal":
        raise ValueError(f"Claude response incomplete or refused: {raw.get('stop_reason')}, {raw.get('stop_details')}")
    texts = [block["text"] for block in raw.get("content", []) if block.get("type") == "text"]
    if not texts:
        raise ValueError("Claude response has no answer text")
    result = json.loads("".join(texts))
    return verbal_result(raw, result, raw.get("model"), raw.get("usage"))


def call_openrouter_decisions(model, question, api_key):
    payload = {
        "model": model,
        "state": question["question"],
        "questions": {"answer": {
            "type": "choice", "instructions": DECISIONS_INSTRUCTIONS,
            "criteria": {label: question["options"][label] for label in "ABCD"},
        }},
    }
    raw = post_json("https://openrouter.ai/api/alpha/decisions", api_key, payload)
    if raw.get("error"):
        raise ValueError(f"OpenRouter decision error: {raw['error']}")
    answer = raw["answers"]["answer"]
    if answer.get("type") != "choice":
        raise ValueError("Expected a choice decision response")
    probabilities = answer["probabilities"]
    if not isinstance(probabilities, dict) or set(probabilities) != set("ABCD"):
        raise ValueError("Decision response did not include all four choice probabilities")
    if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
           or not 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("Invalid decision probabilities")
    if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-3):
        raise ValueError("Decision probabilities do not sum to one")
    letter = answer["choice"]
    if letter not in probabilities:
        raise ValueError("Decision selected an unknown choice")
    return {"answer": letter, "confidence": probabilities[letter],
            "confidence_source": "selected_choice_probability", "probabilities": probabilities,
            "provider_confidence": answer.get("confidence"), "model_returned": raw.get("model"),
            "usage": raw.get("usage"), "raw_response": raw}


def call_openrouter(model, question, api_key, instructions=JSON_INSTRUCTIONS, mode="multiple-choice", settings=None):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt_for(question, mode)},
        ],
    }
    if mode == "free-text":
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "answer_and_confidence", "strict": True, "schema": FREE_TEXT_SCHEMA}}
    if settings:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "answer_and_confidence", "strict": True, "schema": schema_for(mode)}}
        payload["provider"] = settings["provider"]
        payload["max_tokens"] = settings["max_tokens"]
        if "reasoning" in settings:
            payload["reasoning"] = settings["reasoning"]
    raw = post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload,
                    timeout=settings["timeout"] if settings else 120)
    if raw.get("error"):
        raise ValueError(f"OpenRouter error: {raw['error']}")
    choice = raw["choices"][0]
    if settings and choice.get("finish_reason") != "stop":
        raise ValueError(f"OpenRouter response incomplete: {choice.get('finish_reason')}")
    content = choice["message"]["content"]
    result = json.loads(content)
    return verbal_result(raw, result, raw.get("model"), raw.get("usage"))


def target_for_run(target, config):
    target = dict(target)
    provider = target["provider"]
    if provider not in {"openai", "anthropic", "gemini", "openrouter"}:
        return target
    mode = config.get("mode", "multiple-choice")
    unified = config.get("prompt_protocol") in {"unified-v2", "shared-v3", "free-text-v1"}
    if unified:
        instructions = config["classical_instructions"]
    elif provider == "openai":
        instructions = config.get("openai_instructions", INSTRUCTIONS)
    elif provider == "anthropic":
        instructions = config.get("anthropic_settings", {}).get("instructions", INSTRUCTIONS)
    else:
        instructions = config.get("gemini_openrouter_instructions", JSON_INSTRUCTIONS)
    if provider == "openrouter":
        target["settings"] = config.get("openrouter_settings")
    target.update(instructions=instructions, unified=unified, mode=mode)
    return target


def call_model(target, question, api_key):
    mode = target.get("mode", "multiple-choice")
    if mode == "free-text":
        if target["provider"] in {"jev", "decisions", "openrouter-decisions"}:
            raise ValueError("Free-text mode requires a generative LLM")
        # Do not pass the choices or answer key to the provider adapter.
        question = {"question": question["question"]}
    if target["provider"] == "openrouter-decisions":
        return call_openrouter_decisions(target["model"], question, api_key)
    if target["provider"] == "jev":
        return call_jev(target["model"], question, api_key)
    if target["provider"] == "openai":
        return call_openai(target["model"], question, api_key, instructions=target.get("instructions", INSTRUCTIONS), mode=mode)
    if target["provider"] == "decisions":
        return call_decisions(target["model"], question, api_key)
    if target["provider"] == "gemini":
        return call_gemini(target["model"], question, api_key, instructions=target.get("instructions", JSON_INSTRUCTIONS), unified=target.get("unified", False), mode=mode)
    if target["provider"] == "anthropic":
        return call_anthropic(target["model"], question, api_key, instructions=target.get("instructions", INSTRUCTIONS), mode=mode)
    return call_openrouter(target["model"], question, api_key, instructions=target.get("instructions", JSON_INSTRUCTIONS), mode=mode, settings=target.get("settings"))


def validate_result(result, mode="multiple-choice"):
    answer = result["answer"]
    confidence = result["confidence"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a nonempty string")
    if mode == "multiple-choice" and (answer not in "ABCD" or len(answer) != 1):
        raise ValueError(f"Invalid answer: {answer!r}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence: {confidence!r}")


def api_keys_for(targets):
    variables = {"jev": "TYPESAFE_API_KEY", "openai": "OPENAI_API_KEY", "decisions": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openrouter-decisions": "OPENROUTER_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    keys = {}
    for target in targets:
        provider = target["provider"]
        key = os.getenv(variables[provider])
        if not key:
            raise ValueError(f"Set {variables[provider]} before running")
        keys[provider] = key
    return keys


def make_run(args, questions):
    if not args.deployment or args.count is None:
        raise ValueError("A new run needs --deployment and --count")
    if args.count < 1 or args.count > len(questions):
        raise ValueError(f"--count must be between 1 and {len(questions)}")
    if args.delay is not None and args.delay < 0:
        raise ValueError("--delay must be nonnegative")
    targets = args.deployment
    mode = getattr(args, "mode", None) or "multiple-choice"
    if mode == "free-text" and any(t["provider"] in {"jev", "decisions", "openrouter-decisions"} for t in targets):
        raise ValueError("Free-text mode supports openai, anthropic, gemini and openrouter")
    router_options = any(getattr(args, key, None) is not None for key in
                         ("openrouter_max_tokens", "openrouter_host", "openrouter_reasoning"))
    if router_options and any(t["provider"] != "openrouter" for t in targets):
        raise ValueError("OpenRouter settings require OpenRouter-only deployments")
    router_settings = {"provider": {"require_parameters": True}, "max_tokens": 8192, "timeout": 900}
    if getattr(args, "openrouter_max_tokens", None) is not None:
        if args.openrouter_max_tokens < 1:
            raise ValueError("--openrouter-max-tokens must be positive")
        router_settings["max_tokens"] = args.openrouter_max_tokens
    if getattr(args, "openrouter_host", None):
        router_settings["provider"].update(only=[args.openrouter_host], allow_fallbacks=False)
    if getattr(args, "openrouter_reasoning", None):
        router_settings["reasoning"] = ({"enabled": False} if args.openrouter_reasoning == "off"
                                        else {"effort": args.openrouter_reasoning})
    instructions = FREE_TEXT_INSTRUCTIONS if mode == "free-text" else UNIFIED_INSTRUCTIONS
    if len({(item["provider"], item["model"]) for item in targets}) != len(targets):
        raise ValueError("Each deployment must be selected once")
    dataset = json.loads((ROOT / "manifest.json").read_text())
    selection_source = getattr(args, "questions_from", None)
    if selection_source:
        source = json.loads((selection_source / "run.json").read_text())
        if source["dataset_sha256"] != dataset["sha256"]:
            raise ValueError("Question-source run uses a different dataset")
        ids = source["question_ids"][:args.count]
        if len(ids) != args.count or len(set(ids)) != len(ids):
            raise ValueError("Question-source run has insufficient or duplicate question IDs")
        lookup = {q["id"]: q for q in questions}
        selected = [lookup[qid] for qid in ids]
    else:
        selected = random.Random(args.seed).sample(questions, args.count)
    run = {
        "created_at": utc_now(),
        "dataset_name": dataset["name"],
        "dataset_version": dataset["version"],
        "dataset_sha256": dataset["sha256"],
        "seed": args.seed,
        "delay_seconds": args.delay or 0,
        "question_ids": [item["id"] for item in selected],
        "deployments": targets,
        "mode": mode,
        "question_selection": {"method": "prefix_of_run" if selection_source else "seeded_sample",
                               "source_run": str(selection_source.resolve()) if selection_source else None},
        "prompt_protocol": "free-text-v1" if mode == "free-text" else "shared-v3",
        "classical_instructions": instructions,
        "openai_instructions": instructions,
        "anthropic_settings": {"instructions": instructions, "thinking": "adaptive", "effort": "medium", "max_tokens": 16384, "api_version": "2026-10-21"},
        "gemini_openrouter_instructions": instructions,
        "openrouter_settings": router_settings,
        "jev_instructions": JEV_INSTRUCTIONS,
        "decisions_instructions": DECISIONS_INSTRUCTIONS,
    }
    if args.dry_run:
        print(json.dumps({
            "count": args.count,
            "mode": mode,
            "api_calls": args.count * len(targets),
            "deployments": targets,
            "seed": args.seed,
            "delay_seconds": run["delay_seconds"],
            "first_question_ids": run["question_ids"][:10],
        }, indent=2))
        return None, None
    if not getattr(args, "prepare", False):
        api_keys_for(targets)
    output = args.output or RUNS / f"{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    return output, run


def resume_run(args):
    if any(getattr(args, key, None) is not None for key in
           ("openrouter_max_tokens", "openrouter_host", "openrouter_reasoning")):
        raise ValueError("--resume preserves the run's saved OpenRouter settings; create a new run to change them")
    if args.deployment or args.count is not None or args.dry_run or args.delay is not None or getattr(args, "mode", None) or getattr(args, "questions_from", None) or getattr(args, "prepare", False):
        raise ValueError("--resume reads deployments and questions from its existing run")
    output = args.resume
    run = json.loads((output / "run.json").read_text())
    dataset = json.loads((ROOT / "manifest.json").read_text())
    if run["dataset_sha256"] != dataset["sha256"]:
        raise ValueError("The dataset differs from this run's recorded dataset")
    api_keys_for(run["deployments"])
    return output, run


def current_results(path):
    latest = {}
    if path.exists():
        for row in read_jsonl(path):
            latest[(row["question_id"], row["provider"], row["model_requested"])] = row
    return latest


def run_questions(output, run, questions, keys, concurrency=1):
    """Only the coordinator writes results; workers perform independent requests."""
    if concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    # Preserve the existing pacing semantics for runs with a configured delay.
    if concurrency > 1 and run.get("delay_seconds", 0):
        raise ValueError("Parallel requests require a run with --delay 0")
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another runner is already writing to this run")
        stop_event = threading.Event()
        def stop_requested(signum, frame):
            stop_event.set()
            print("Stopping: saving in-flight responses before exiting. Please wait.", flush=True)
        previous = signal.signal(signal.SIGINT, stop_requested)
        try:
            return execute_questions(output, run, questions, keys, concurrency, stop_event)
        finally:
            signal.signal(signal.SIGINT, previous)


def execute_questions(output, run, questions, keys, concurrency, stop_event):
    api_keys = api_keys_for(run["deployments"])
    results_path = output / "results.jsonl"
    latest = current_results(results_path)
    tasks = [(qid, target) for qid in run["question_ids"] for target in run["deployments"]]
    total = len(tasks)
    pending = [(qid, target) for qid, target in tasks
               if latest.get((qid, target["provider"], target["model"]), {}).get("status") != "ok"]
    completed = total - len(pending)
    with (output / "executions.jsonl").open("a") as handle:
        handle.write(json.dumps({"started_at": utc_now(), "concurrency": concurrency,
                                 "remaining": len(pending)}) + "\n")

    def request(task):
        question_id, target = task
        start = time.monotonic()
        row = {
            "question_id": question_id, "provider": target["provider"],
            "model_requested": target["model"], "correct_option": keys[question_id]["correct_option"],
            "timestamp": utc_now(),
        }
        fatal_error = None
        try:
            response = call_model(target_for_run(target, run), questions[question_id], api_keys[target["provider"]])
            mode = run.get("mode", "multiple-choice")
            validate_result(response, mode)
            row.update(response)
            row["mode"] = mode
            if mode == "free-text":
                row.pop("correct_option")
                row["correct"] = None
                row["grading_status"] = "pending"
            else:
                row["correct"] = response["answer"] == row["correct_option"]
            row["status"] = "ok"
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            row.update({"status": "error", "error": str(error)})
            if isinstance(error, APIRequestError):
                fatal_error = str(error)
        row["latency_ms"] = round((time.monotonic() - start) * 1000)
        return row, fatal_error

    stopped = False
    failure = None
    iterator = iter(pending)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        active = set()

        def fill():
            while not stopped and not stop_event.is_set() and len(active) < concurrency:
                task = next(iterator, None)
                if task is None:
                    break
                active.add(executor.submit(request, task))

        fill()
        while active:
            try:
                done, _ = concurrent.futures.wait(active, timeout=0.25,
                    return_when=concurrent.futures.FIRST_COMPLETED)
            except KeyboardInterrupt:
                stopped = True
                print("Stopping: saving in-flight responses before exiting. Please wait.", flush=True)
                continue
            for future in done:
                row, fatal_error = future.result()
                with results_path.open("a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                identity = (row["question_id"], row["provider"], row["model_requested"])
                latest[identity] = row
                active.remove(future)
                completed += 1
                print(f"{completed}/{total} {row['provider']}:{row['model_requested']} {row['question_id']} {row['status']}", flush=True)
                if fatal_error:
                    stopped = True
                    failure = failure or fatal_error
            if done and not stopped and run.get("delay_seconds", 0):
                try:
                    time.sleep(run["delay_seconds"])
                except KeyboardInterrupt:
                    stopped = True
            fill()
    successes = sum(latest.get((qid, t["provider"], t["model"]), {}).get("status") == "ok"
                    for qid, t in tasks)
    print(f"Results: {results_path}")
    print(f"Completed: {successes}/{total}; remaining or failed: {total - successes}")
    if failure:
        raise ValueError(f"Stopped after API failure; in-flight results saved: {failure}")
    return total - successes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=deployment, action="append", help="Repeat jev:MODEL, openai:MODEL, decisions:MODEL, gemini:MODEL, anthropic:MODEL, openrouter:MODEL, or openrouter-decisions:MODEL")
    parser.add_argument("--mode", choices=["multiple-choice", "free-text"], help="Answer format for a new run (default: multiple-choice)")
    parser.add_argument("--questions-from", type=Path, help="Use the first --count question IDs from an existing run")
    parser.add_argument("--prepare", action="store_true", help="Create a run manifest without API calls or requiring keys")
    parser.add_argument("--openrouter-max-tokens", type=int, help="Output token limit for new OpenRouter runs")
    parser.add_argument("--openrouter-host", help="Pin a new OpenRouter run to one host slug, with no fallback")
    parser.add_argument("--openrouter-reasoning", choices=["off", "low", "medium", "high"], help="Reasoning setting for new OpenRouter runs")
    parser.add_argument("--count", type=int, help="Number of questions to sample")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--delay", type=float, help="Minimum seconds between requests, recorded in the run")
    parser.add_argument("--concurrency", type=int, default=1, help="Requests in flight (default: 1); also supported on resume")
    parser.add_argument("--output", type=Path, help="New run directory (default: runs/<timestamp>)")
    parser.add_argument("--resume", type=Path, help="Resume an existing run directory")
    parser.add_argument("--dry-run", action="store_true", help="Show selection and call count without API requests")
    args = parser.parse_args()

    try:
        if args.concurrency < 1:
            raise ValueError("--concurrency must be at least 1")
        load_local_keys()
        questions_list = read_jsonl(QUESTIONS)
        questions = {item["id"]: item for item in questions_list}
        keys = {item["id"]: item for item in read_jsonl(KEYS)}
        output, run = resume_run(args) if args.resume else make_run(args, questions_list)
        if run is not None and args.prepare:
            print(f"Prepared: {output}")
            print(f"Resume with: python3 run.py --resume {output} --concurrency {args.concurrency}")
        elif run is not None:
            if run_questions(output, run, questions, keys, args.concurrency):
                sys.exit(1)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
