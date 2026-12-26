"""Provider adapters, response parsing and retry handling."""

import http.client
import json
import math
import time
import urllib.error
import urllib.request
from urllib.parse import quote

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
