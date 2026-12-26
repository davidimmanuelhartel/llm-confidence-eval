import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import run
from src import inference, datasets

EXPERIMENT = json.loads((run.ROOT / "models.json").read_text())
MODELS = {m["id"]: m for m in EXPERIMENT["models"]}
QUESTION = {"id": "q0", "question": "Which is correct?",
            "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"}}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        # Every test must remain offline, including failure paths.
        guard = patch.object(inference.urllib.request, "urlopen", side_effect=AssertionError("Unexpected network request"))
        guard.start()
        self.addCleanup(guard.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        self.model = MODELS["gpt-6-luna"]
        self.path = self.output / "gpt-6-luna.jsonl"
        self.questions = {f"q{i}": {**QUESTION, "id": f"q{i}"} for i in range(8)}
        self.order = list(self.questions)
        self.keys = dict.fromkeys(self.order, "B")

    def row(self, qid, status="ok"):
        row = {"question_id": qid, "provider": "openai", "model_requested": "gpt-6-luna",
               "benchmark_sha256": "fixture", "correct_option": "B", "status": status}
        if status == "ok":
            row.update(answer="B", confidence=.8, correct=True)
        else:
            row["error"] = "previous failure"
        return row

    def execute(self, count=8, concurrency=2, stop=None):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            return run.run_model(self.path, self.model, EXPERIMENT, "fixture", self.questions,
                                 self.keys, self.order, count, concurrency, stop or threading.Event())

    def test_decision_confidence_uses_selected_probability(self):
        probabilities = {"A": .1, "B": .7, "C": .1, "D": .1}
        answer = {"type": "choice", "name": "answer", "choice": "B",
                  "confidence": .6, "probabilities": probabilities}
        for slug in ["jev", "openai-decisions", "liquid-d1"]:
            raw = {"answers": {"answer": answer}}
            if slug == "openai-decisions":
                raw = {"answers": [{**answer, "probabilities": [
                    {"value": k, "probability": v} for k, v in probabilities.items()]}]}
            with self.subTest(slug=slug), patch.object(inference, "post_json", return_value=raw):
                result = run.call_model(MODELS[slug], QUESTION, "test-key", EXPERIMENT)
                self.assertEqual(result["confidence"], .7)
                self.assertEqual(result["provider_confidence"], .6)
                self.assertEqual(result["confidence_source"], "selected_choice_probability")

    def test_jev_rounded_probabilities_are_preserved(self):
        raw = {"answers": {"answer": {"choice": "B", "probabilities": {
            "A": .11, "B": .7, "C": .1, "D": .1}}}}
        with patch.object(inference, "post_json", return_value=raw):
            result = run.call_model(MODELS["jev"], QUESTION, "test-key", EXPERIMENT)
        self.assertEqual(result["confidence"], .7)
        self.assertEqual(result["probabilities"], raw["answers"]["answer"]["probabilities"])

    def test_generative_models_share_instructions_and_question(self):
        answer = '{"answer":"B","confidence":0.8}'
        responses = {
            "gpt-6-luna": {"output": [{"content": [{"type": "output_text", "text": answer}]}]},
            "gemini-3.8-flash": {"candidates": [{"content": {"parts": [{"text": answer}]}}]},
            "claude-sonnet-5.5": {"stop_reason": "end_turn", "content": [{"type": "text", "text": answer}]},
            "qwen-3.8-flash": {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]},
        }
        captured = {}
        for slug, raw in responses.items():
            with patch.object(inference, "post_json", return_value=raw) as post:
                result = run.call_model(MODELS[slug], QUESTION, "test-key", EXPERIMENT)
                self.assertEqual(result["confidence"], .8)
                captured[slug] = post.call_args.args[2]
        instruction = EXPERIMENT["generative_instructions"]
        prompt = "Which is correct?\nA. Alpha\nB. Beta\nC. Gamma\nD. Delta"
        self.assertEqual(captured["gpt-6-luna"]["instructions"], instruction)
        self.assertEqual(captured["gpt-6-luna"]["input"], prompt)
        self.assertEqual(captured["gemini-3.8-flash"]["systemInstruction"]["parts"][0]["text"], instruction)
        self.assertEqual(captured["gemini-3.8-flash"]["contents"][0]["parts"][0]["text"], prompt)
        self.assertEqual(captured["claude-sonnet-5.5"]["system"], instruction)
        self.assertEqual(captured["claude-sonnet-5.5"]["messages"][0]["content"], prompt)
        self.assertEqual(captured["qwen-3.8-flash"]["messages"], [
            {"role": "system", "content": instruction}, {"role": "user", "content": prompt}])

    def test_model_specific_host_and_reasoning_settings(self):
        raw = {"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"B","confidence":0.8}'}}]}
        for slug in ("qwen-3.8-flash", "llama-3.3-70b"):
            with patch.object(inference, "post_json", return_value=raw) as post:
                run.call_model(MODELS[slug], QUESTION, "test-key", EXPERIMENT)
            payload = post.call_args.args[2]
            self.assertEqual(payload["max_tokens"], 256)
            if slug.startswith("qwen"):
                self.assertEqual(payload["reasoning"], {"enabled": False})
            else:
                self.assertEqual(payload["provider"]["only"], ["deepinfra"])
                self.assertFalse(payload["provider"]["allow_fallbacks"])

    def test_incomplete_outputs_are_not_scored(self):
        for slug, raw in [
            ("claude-haiku-5.5", {"stop_reason": "max_tokens", "content": []}),
            ("grok-4.3", {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}),
        ]:
            with self.subTest(slug=slug), patch.object(inference, "post_json", return_value=raw):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    run.call_model(MODELS[slug], QUESTION, "test-key", EXPERIMENT)

    def test_invalid_confidence_is_rejected(self):
        for value in [float("nan"), float("inf"), -.1, 1.1, True, "0.8"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                inference.validate_result({"answer": "B", "confidence": value})

    def test_resume_skips_successes_and_replaces_errors(self):
        previous = self.row("q0")
        run.save_results(self.path, {"q0": previous, "q1": self.row("q1", "error")}, self.order)
        with patch.object(run, "call_model", return_value={"answer": "B", "confidence": .8}) as call:
            self.assertEqual(self.execute(), 0)
            self.assertEqual(call.call_count, 7)
            self.assertEqual(self.execute(), 0)
            self.assertEqual(call.call_count, 7)
        rows = datasets.read_jsonl(self.path)
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["question_id"] for r in rows], self.order)
        self.assertEqual(rows[0], previous)
        self.assertTrue(all(r["correct"] for r in rows))

    def test_stop_drains_active_requests(self):
        barrier = threading.Barrier(2)
        stop = threading.Event()
        def response(*args):
            barrier.wait(timeout=5)
            stop.set()
            return {"answer": "B", "confidence": .8}
        with patch.object(run, "call_model", side_effect=response) as call:
            self.assertEqual(self.execute(stop=stop), 6)
            self.assertEqual(call.call_count, 2)
        self.assertEqual(len(datasets.read_jsonl(self.path)), 2)

    def test_fatal_failure_saves_other_inflight_response(self):
        barrier = threading.Barrier(2)
        def response(model, question, *args):
            barrier.wait(timeout=5)
            if question["id"] == "q0":
                raise run.APIRequestError("quota exhausted")
            run.time.sleep(.05)
            return {"answer": "B", "confidence": .8}
        with patch.object(run, "call_model", side_effect=response):
            with self.assertRaisesRegex(run.APIRequestError, "in-flight results saved"):
                self.execute()
        rows = datasets.read_jsonl(self.path)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["status"] for r in rows}, {"ok", "error"})

    def test_settings_mismatch_refuses_to_mix_results(self):
        run.save_results(self.path, {"q0": {**self.row("q0"), "benchmark_sha256": "other"}}, self.order)
        before = self.path.read_bytes()
        with patch.object(run, "call_model") as call, self.assertRaisesRegex(ValueError, "settings differ"):
            self.execute()
        call.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_concurrent_writer_is_rejected(self):
        with self.path.with_suffix(".lock").open("a") as lock:
            run.fcntl.flock(lock, run.fcntl.LOCK_EX | run.fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "Another process"):
                self.execute()

    def test_dry_run_needs_no_keys_and_creates_no_files(self):
        destination = self.output / "new"
        with patch.object(run, "load_local_keys") as keys, patch.object(run, "call_model") as call:
            self.assertEqual(run.main(["--model", "all", "--count", "10", "--dry-run", "--output", str(destination)]), 0)
        keys.assert_not_called()
        call.assert_not_called()
        self.assertFalse(destination.exists())

    def test_published_results_cannot_be_overwritten(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            run.main(["--model", "jev", "--output", str(run.ROOT / "results")])
        self.assertEqual(error.exception.code, 2)

    def test_cli_runs_resumes_without_keys_and_extends_same_sample(self):
        argv = ["--model", "gpt-6-luna", "--output", str(self.output)]
        with patch.object(run, "load_local_keys"), patch.object(run, "call_model",
                return_value={"answer": "B", "confidence": .8}) as call:
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
                self.assertEqual(run.main([*argv, "--count", "3"]), 0)
            before = self.path.read_bytes()
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(run.main([*argv, "--count", "3"]), 0)
            self.assertEqual(self.path.read_bytes(), before)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
                self.assertEqual(run.main([*argv, "--count", "5"]), 0)
            self.assertEqual(call.call_count, 5)
        _, questions, _ = run.load_dataset()
        order = run.random.Random(EXPERIMENT["seed"]).sample(questions, len(questions))
        self.assertEqual([r["question_id"] for r in datasets.read_jsonl(self.path)], [q["id"] for q in order[:5]])

    def test_completed_journal_is_compacted_on_resume(self):
        rows = [self.row("q0", "error"), self.row("q0")]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with patch.object(run, "call_model") as call:
            self.assertEqual(self.execute(count=1), 0)
        call.assert_not_called()
        self.assertEqual(datasets.read_jsonl(self.path), [self.row("q0")])

    def test_summary_compares_only_shared_successful_questions(self):
        first, second = MODELS["gpt-6-luna"], MODELS["jev"]
        manifest = {"sha256": {"fixture": "dataset"}}
        for model, rows in [(first, [self.row("q0"), self.row("q1")]),
                            (second, [self.row("q0"), self.row("q1", "error")])]:
            for row in rows:
                row.update(provider=model["provider"], model_requested=model["model"],
                           benchmark_sha256=run.fingerprint(model, EXPERIMENT, manifest))
            run.save_results(self.output / f"{model['id']}.jsonl", {r["question_id"]: r for r in rows}, self.order)
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            run.summarize(self.output, [first, second], EXPERIMENT, manifest, self.keys)
        self.assertIn("2 models; 1 shared", captured.getvalue())
        self.assertEqual(captured.getvalue().count("100.0%"), 2)

    def test_protocol_fingerprint_changes_with_prompt_or_model_settings(self):
        manifest = {"sha256": {"questions": "abc"}}
        before = run.fingerprint(self.model, EXPERIMENT, manifest)
        changed = copy.deepcopy(EXPERIMENT)
        changed["generative_instructions"] += " Different prompt."
        self.assertNotEqual(before, run.fingerprint(self.model, changed, manifest))
        self.assertNotEqual(before, run.fingerprint({**self.model, "model": "other"}, EXPERIMENT, manifest))

    def test_quota_failure_does_not_retry_or_expose_key(self):
        body = json.dumps({"error": {"type": "insufficient_quota", "message": "test-key"}}).encode()
        error = urllib.error.HTTPError("https://example.com", 429, "quota", {}, io.BytesIO(body))
        with patch.object(inference.urllib.request, "urlopen", side_effect=error) as request:
            with self.assertRaises(run.APIRequestError) as caught:
                inference.post_json("https://example.com", "test-key", {})
        self.assertEqual(request.call_count, 1)
        self.assertNotIn("test-key", str(caught.exception))

    def test_transient_connection_failure_retries(self):
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(b'{"ok":true}')
        with patch.object(inference.urllib.request, "urlopen", side_effect=[
            inference.http.client.RemoteDisconnected("closed"), response]) as request, patch.object(run.time, "sleep"):
            self.assertEqual(inference.post_json("https://example.com", "test-key", {}), {"ok": True})
        self.assertEqual(request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
