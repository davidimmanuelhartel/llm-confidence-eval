"""Checks provider adapters without sending API requests."""

import argparse
import http.client
import unittest
from unittest.mock import patch

import run


QUESTION = {
    "question": "Which city is the capital of Denmark?",
    "options": {"A": "Oslo", "B": "Copenhagen", "C": "Berlin", "D": "Paris"},
}


class FreeProviderTests(unittest.TestCase):
    def test_openrouter_decisions_uses_choice_probability(self):
        target = run.deployment("openrouter-decisions:microsoft/microsoft-decision-1")
        raw = {"model": "microsoft/microsoft-decision-1-20261009", "provider": "Azure",
               "answers": {"answer": {"type": "choice", "choice": "B", "confidence": 0.6,
                                      "probabilities": {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}}},
               "usage": {"input_tokens": 100}}
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_model(target, QUESTION, "test-key")
        self.assertEqual(post.call_args.args[0], "https://openrouter.ai/api/alpha/decisions")
        payload = post.call_args.args[2]
        self.assertEqual(payload["state"], QUESTION["question"])
        self.assertEqual(payload["questions"]["answer"]["criteria"], QUESTION["options"])
        self.assertEqual(payload["questions"]["answer"]["instructions"], run.JEV_INSTRUCTIONS)
        self.assertNotIn("messages", payload)
        self.assertEqual(result["confidence"], 0.7)
        self.assertEqual(result["provider_confidence"], 0.6)
        self.assertEqual(result["confidence_source"], "selected_choice_probability")
        with self.assertRaisesRegex(ValueError, "generative"):
            run.call_model({**target, "mode":"free-text"}, QUESTION, "test-key")
        for invalid in [{"A": 0.1}, {"A": 0.1, "B": float('nan'), "C": 0.1, "D": 0.1},
                        {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.1}]:
            raw["answers"]["answer"]["probabilities"] = invalid
            with patch.object(run, "post_json", return_value=raw), self.assertRaises(ValueError):
                run.call_model(target, QUESTION, "test-key")

    def test_openai_decisions_choice_probabilities(self):
        raw = {
            "answers": [{
                "type": "choice", "name": "answer", "choice": "B", "confidence": 0.71,
                "probabilities": [
                    {"value": "A", "probability": 0.05},
                    {"value": "B", "probability": 0.8},
                    {"value": "C", "probability": 0.1},
                    {"value": "D", "probability": 0.05},
                ],
            }],
            "model": "gpt-6-luna", "usage": {"input_tokens": 40},
        }
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_decisions("gpt-6-luna", QUESTION, "test-key")
        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/decisions")
        payload = post.call_args.args[2]
        self.assertEqual(payload["input"], QUESTION["question"])
        self.assertEqual([choice["description"] for choice in payload["questions"][0]["choices"]], list(QUESTION["options"].values()))
        self.assertEqual(result["answer"], "B")
        self.assertEqual(result["confidence"], 0.8)
        self.assertEqual(result["provider_confidence"], 0.71)
        self.assertEqual(result["confidence_source"], "selected_choice_probability")
        self.assertEqual(run.deployment("decisions:gpt-6-luna")["model"], "gpt-6-luna")

    def test_openai_responses_still_uses_verbal_probability(self):
        raw = {"output": [{"content": [{"type": "output_text", "text": '{"answer":"B","confidence":0.9}'}]}], "model": "gpt-4o-mini"}
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_openai("gpt-4o-mini", QUESTION, "test-key")
        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/responses")
        self.assertEqual(result["confidence"], 0.9)
        self.assertEqual(result["confidence_source"], "verbal_probability")

    def test_closed_connection_is_retried(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

        with patch.object(run.urllib.request, "urlopen", side_effect=[
            http.client.RemoteDisconnected("closed"), Response(),
        ]) as open_url, patch.object(run.json, "load", return_value={"ok": True}), patch.object(run.time, "sleep"):
            self.assertEqual(run.post_json("https://example.com", "test-key", {}), {"ok": True})
        self.assertEqual(open_url.call_count, 2)

    def test_gemini_result_and_request(self):
        raw = {
            "candidates": [{"content": {"parts": [{"text": '{"answer":"B","confidence":0.8}'}]}}],
            "modelVersion": "gemini-3.1-flash-lite-001",
            "usageMetadata": {"totalTokenCount": 30},
        }
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_gemini("gemini-3.1-flash-lite", QUESTION, "test-key")
        self.assertEqual(result["answer"], "B")
        self.assertEqual(result["confidence"], 0.8)
        self.assertEqual(result["model_returned"], raw["modelVersion"])
        self.assertEqual(post.call_args.kwargs["key_header"], "x-goog-api-key")
        self.assertEqual(post.call_args.args[2]["generationConfig"]["responseMimeType"], "application/json")

    def test_argon_uses_longer_timeout_with_same_prompt(self):
        raw = {"candidates": [{"content": {"parts": [{"text": '{"answer":"B","confidence":0.8}'}]}}]}
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_gemini("gemini-4-argon", QUESTION, "test-key")
        self.assertEqual(post.call_args.kwargs["timeout"], 900)
        self.assertEqual(post.call_args.kwargs["key_header"], "x-goog-api-key")
        self.assertEqual(post.call_args.args[2]["contents"][0]["parts"][0]["text"], run.JSON_INSTRUCTIONS + "\n\n" + run.prompt_for(QUESTION))
        self.assertEqual(result["answer"], "B")

    def test_anthropic_parses_answer_without_thinking(self):
        raw = {"stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": '{"answer":"B","confidence":0.82}'}],
            "model": "claude-sonnet-5-5", "usage": {"input_tokens": 100, "output_tokens": 80}}
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_model(run.deployment("anthropic:claude-sonnet-5-5"), QUESTION, "test-key")
        self.assertEqual(result["answer"], "B")
        self.assertEqual(result["confidence"], .82)
        self.assertEqual(result["confidence_source"], "verbal_probability")
        self.assertEqual(post.call_args.args[0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(post.call_args.kwargs["key_header"], "x-api-key")
        self.assertEqual(post.call_args.kwargs["extra_headers"]["anthropic-version"], "2026-10-21")
        self.assertEqual(post.call_args.args[2]["output_config"]["effort"], "medium")

    def test_anthropic_rejects_truncated_and_refused_responses(self):
        for stop,details in [("max_tokens",None),("end_turn",{"type":"refusal"})]:
            raw = {"stop_reason": stop,"stop_details":details,"content":[{"type":"text","text":'{"answer":"B","confidence":0.8}'}]}
            with patch.object(run,"post_json",return_value=raw):
                with self.assertRaisesRegex(ValueError,"incomplete or refused"):
                    run.call_anthropic("claude-sonnet-5-5",QUESTION,"test-key")

    def test_transport_sends_anthropic_headers(self):
        response=unittest.mock.MagicMock()
        response.__enter__.return_value=response
        with patch.object(run.urllib.request,"urlopen",return_value=response) as request, patch.object(run.json,"load",return_value={}):
            run.post_json("https://api.anthropic.com/v1/messages","test-key",{},key_header="x-api-key",extra_headers={"anthropic-version":"2026-10-21"})
        headers={k.lower():v for k,v in request.call_args.args[0].header_items()}
        self.assertEqual(headers['x-api-key'],'test-key')
        self.assertEqual(headers['anthropic-version'],'2026-10-21')
        self.assertNotIn('authorization',headers)

    def test_unified_instructions_and_question_match_across_providers(self):
        from unittest.mock import MagicMock
        captured = {}
        config = {"prompt_protocol": "unified-v2", "classical_instructions": run.UNIFIED_INSTRUCTIONS}
        responses = {
            "openai": {"output":[{"content":[{"type":"output_text","text":'{"answer":"B","confidence":0.8}'}]}]},
            "gemini": {"candidates":[{"content":{"parts":[{"text":'{"answer":"B","confidence":0.8}'}]}}]},
            "anthropic": {"stop_reason":"end_turn","content":[{"type":"text","text":'{"answer":"B","confidence":0.8}'}]},
            "openrouter": {"choices":[{"message":{"content":'{"answer":"B","confidence":0.8}'}}]},
        }
        for provider,raw in responses.items():
            with patch.object(run,"post_json",return_value=raw) as post:
                run.call_model(run.target_for_run({"provider":provider,"model":"test"},config),QUESTION,"test-key")
                captured[provider]=post.call_args.args[2]
        self.assertEqual(captured['openai']['instructions'],run.UNIFIED_INSTRUCTIONS)
        self.assertEqual(captured['anthropic']['system'],run.UNIFIED_INSTRUCTIONS)
        self.assertEqual(captured['gemini']['systemInstruction']['parts'][0]['text'],run.UNIFIED_INSTRUCTIONS)
        self.assertEqual(captured['openrouter']['messages'][0]['content'],run.UNIFIED_INSTRUCTIONS)
        self.assertEqual(captured['openai']['input'],run.prompt_for(QUESTION))
        self.assertEqual(captured['gemini']['contents'][0]['parts'][0]['text'],run.prompt_for(QUESTION))
        for provider in ['anthropic','openrouter']:
            self.assertEqual(captured[provider]['messages'][-1]['content'],run.prompt_for(QUESTION))

    def test_legacy_resume_preserves_saved_prompt_and_gemini_placement(self):
        config = {"gemini_openrouter_instructions":"saved instruction", "openai_instructions":"saved OpenAI", "anthropic_settings":{"instructions":"saved Claude"}}
        target=run.target_for_run({"provider":"gemini","model":"test"},config)
        raw={"candidates":[{"content":{"parts":[{"text":'{"answer":"B","confidence":0.8}'}]}}]}
        with patch.object(run,"post_json",return_value=raw) as post:
            run.call_model(target,QUESTION,"test-key")
        payload=post.call_args.args[2]
        self.assertNotIn('systemInstruction',payload)
        self.assertEqual(payload['contents'][0]['parts'][0]['text'],'saved instruction\n\n'+run.prompt_for(QUESTION))
        self.assertEqual(run.target_for_run({'provider':'openai'},config)['instructions'],'saved OpenAI')
        self.assertEqual(run.target_for_run({'provider':'anthropic'},config)['instructions'],'saved Claude')

    def test_openrouter_result_and_free_model(self):
        model = "nvidia/nemotron-3-ultra-550b-a55b:free"
        raw = {
            "choices": [{"message": {"content": '{"answer":"B","confidence":0.65}'}}],
            "model": model,
            "usage": {"total_tokens": 40},
        }
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_openrouter(model, QUESTION, "test-key")
        self.assertEqual(result["confidence"], 0.65)
        self.assertEqual(result["model_returned"], model)
        self.assertEqual(post.call_args.args[2]["model"], model)
        self.assertEqual(run.deployment("openrouter:" + model)["model"], model)
        self.assertEqual(run.deployment("openrouter:x-ai/grok-4.7")["model"], "x-ai/grok-4.7")
        with self.assertRaises(argparse.ArgumentTypeError):
            run.deployment("openrouter:openrouter/auto")

    def test_paid_openrouter_schema_and_resume_settings(self):
        settings = {"provider": {"require_parameters": True}, "max_tokens": 8192, "timeout": 900, "reasoning": {"enabled": False}}
        config = {"prompt_protocol": "shared-v3", "classical_instructions": run.UNIFIED_INSTRUCTIONS,
                  "openrouter_settings": settings}
        target = run.target_for_run(run.deployment("openrouter:qwen/qwen3.8-flash"), config)
        raw = {"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"B","confidence":0.8}'}}], "model": target["model"]}
        with patch.object(run, "post_json", return_value=raw) as post:
            result = run.call_model(target, QUESTION, "test-key")
        payload = post.call_args.args[2]
        self.assertEqual(payload["messages"][0]["content"], run.UNIFIED_INSTRUCTIONS)
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], run.schema_for("multiple-choice"))
        self.assertEqual(payload["provider"], {"require_parameters": True})
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertEqual(payload["reasoning"], {"enabled": False})
        self.assertEqual(result["confidence"], 0.8)
        self.assertIsNone(run.target_for_run(target, {"prompt_protocol":"shared-v3", "classical_instructions":run.UNIFIED_INSTRUCTIONS})["settings"])
        raw["choices"][0]["finish_reason"] = "length"
        with patch.object(run, "post_json", return_value=raw), self.assertRaisesRegex(ValueError, "incomplete"):
            run.call_model(target, QUESTION, "test-key")


class ParallelRunnerTests(unittest.TestCase):
    def test_parallel_resume_preserves_successes(self):
        import tempfile
        import threading
        from pathlib import Path
        barrier = threading.Barrier(3)
        questions = {str(i): QUESTION for i in range(7)}
        keys = {qid: {"correct_option": "B"} for qid in questions}
        config = {"question_ids": list(questions), "deployments": [{"provider": "openai", "model": "test"}]}
        calls = []
        def respond(target, question, key):
            calls.append(1)
            barrier.wait(timeout=3)
            return {"answer": "B", "confidence": 0.8}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            previous = {"question_id": "0", "provider": "openai", "model_requested": "test", "status": "ok"}
            (output / "results.jsonl").write_text(run.json.dumps(previous) + "\n")
            with patch.object(run, "api_keys_for", return_value={"openai": "test"}), patch.object(run, "call_model", side_effect=respond):
                self.assertEqual(run.run_questions(output, config, questions, keys, 3), 0)
                self.assertEqual(run.run_questions(output, config, questions, keys, 3), 0)
            rows = run.read_jsonl(output / "results.jsonl")
            self.assertEqual(len(rows), 7)
            self.assertEqual(len(calls), 6)
            self.assertEqual(len({row["question_id"] for row in rows}), 7)
            self.assertEqual(rows[0], previous)

    def test_stop_request_saves_active_answers_without_scheduling_more(self):
        import tempfile
        import threading
        from pathlib import Path
        stop = threading.Event()
        questions = {str(i): QUESTION for i in range(8)}
        keys = {qid: {"correct_option": "B"} for qid in questions}
        config = {"question_ids": list(questions), "deployments": [{"provider": "openai", "model": "test"}]}
        barrier = threading.Barrier(2)
        def respond(*args):
            barrier.wait(timeout=3)
            stop.set()
            return {"answer": "B", "confidence": 0.8}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(run, "api_keys_for", return_value={"openai": "test"}), patch.object(run, "call_model", side_effect=respond):
                self.assertEqual(run.execute_questions(output, config, questions, keys, 2, stop), 6)
            self.assertEqual(len(run.read_jsonl(output / "results.jsonl")), 2)

    def test_fatal_failure_drains_inflight_and_stops_scheduling(self):
        import tempfile
        import threading
        from pathlib import Path
        barrier = threading.Barrier(2)
        questions = {str(i): dict(QUESTION, id=str(i)) for i in range(8)}
        keys = {qid: {"correct_option": "B"} for qid in questions}
        config = {"question_ids": list(questions), "deployments": [{"provider": "openai", "model": "test"}]}
        def respond(target, question, key):
            barrier.wait(timeout=3)
            if question["id"] == "0":
                raise run.APIRequestError("quota exhausted")
            run.time.sleep(0.05)
            return {"answer": "B", "confidence": 0.8}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(run, "api_keys_for", return_value={"openai": "test"}), patch.object(run, "call_model", side_effect=respond):
                with self.assertRaisesRegex(ValueError, "in-flight results saved"):
                    run.run_questions(output, config, questions, keys, 2)
            rows = run.read_jsonl(output / "results.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["status"] for row in rows}, {"ok", "error"})


if __name__ == "__main__":
    unittest.main()
