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
        with self.assertRaises(argparse.ArgumentTypeError):
            run.deployment("openrouter:nvidia/nemotron-3-ultra-550b-a55b")


if __name__ == "__main__":
    unittest.main()
