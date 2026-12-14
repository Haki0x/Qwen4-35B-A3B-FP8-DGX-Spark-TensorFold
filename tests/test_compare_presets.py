"""Exercise capture through client.py's real stream parser, with no network or model."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_presets as bench  # noqa: E402


def stream(size, change):
    ids = list(range(64))
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    tf = dict(enable_thinking=False, sampling="greedy", token_ids=ids, token_sha=digest[:12], token_sha256=digest,
              prefill_seconds=1, seconds=1, tokens_per_second=63)
    usage = dict(prompt_tokens=size * 1024, completion_tokens=64, total_tokens=size * 1024 + 64,
                 prompt_tokens_details={"cached_tokens": 16}, completion_tokens_details={"reasoning_tokens": 0})
    last = dict(choices=[dict(delta={}, finish_reason="length")], tensorfold=tf)
    change(tf, usage, last)
    chunks = [dict(choices=[dict(delta=dict(role="assistant"))]), dict(choices=[dict(delta=dict(content="private"))]),
              dict(choices=[dict(delta=dict(content=" reply"))]), last, dict(choices=[], usage=usage)]
    return io.BytesIO(("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode())


class ComparePresets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.first, self.second = Path(tmp.name) / "a.json", Path(tmp.name) / "b.json"
        self.requests = []
        self.change = lambda tf, usage, last: None
        self.start_patch(bench.client, "model_id", return_value="private model")
        self.http = self.start_patch(bench.client, "_open", side_effect=self.open_stream)
        self.start_patch(bench.time, "perf_counter", side_effect=[0, 1, 2] * 12)

    def start_patch(self, target, name, **kwargs):
        p = patch.object(target, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def open_stream(self, path, body, timeout):
        self.assertEqual(path, "/v1/chat/completions")
        self.requests.append(body)
        return stream(int(body["messages"][0]["content"].split()[0]), self.change)

    def invoke(self, *args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = bench.main(list(map(str, args)))
        self.assertEqual(code, expected, err.getvalue())
        self.assertNotIn("private", out.getvalue() + err.getvalue())
        if expected:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
        return out.getvalue()

    def test_capture_then_offline_compare(self):
        self.invoke("capture", self.first)
        raw = self.first.read_text()
        report = json.loads(raw)
        self.assertEqual(report["sizes"], [4, 64])
        self.assertEqual(report["seed"], 42)
        self.assertEqual(len(self.requests), 2)
        self.assertNotIn("private", raw)
        self.assertNotIn('"token_ids"', raw)
        for body, row in zip(self.requests, report["rows"]):
            text = body["messages"][0]["content"]
            self.assertNotIn(text[:80], raw)
            self.assertEqual(body, dict(model="private model", messages=[dict(role="user", content=text)],
                                        temperature=0.0, max_tokens=64, return_token_ids=True, stream=True,
                                        stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False}))
            self.assertEqual(row["answer_sha256"], hashlib.sha256(b"private reply").hexdigest())
            self.assertEqual((row["wall_s"], row["ttft_s"], row["generated_tokens"]), (2, 1, 64))
        self.http.reset_mock()
        report["rows"][0].update(wall_s=3, ttft_s=0.5, prefill_s=0.5, decode_s=2)
        self.second.write_text(json.dumps(report))
        table = self.invoke("compare", self.first, self.second)
        self.http.assert_not_called()
        self.assertIn("4096   ", table)
        self.assertIn("4080.0", table)
        self.assertIn("31.50", table)
        self.assertIn("change +50.0% -50.0% +100.0% -50.0%", " ".join(table.split()))

    def test_opt_in_and_seed(self):
        self.invoke("capture", self.first, "--sizes", 256, "--seed", 7)
        self.assertEqual(len(self.requests), 1)
        text = self.requests[0]["messages"][0]["content"]
        self.assertEqual(text, bench.prompt(7, 256))
        self.assertNotEqual(text[:32], bench.prompt(7, 4)[:32])
        self.assertNotEqual(text[:32], bench.prompt(8, 256)[:32])
        self.invoke("capture", self.first, expected=2)
        self.invoke("capture", self.second, "--sizes", 4, 4, expected=1)
        self.assertEqual(len(self.requests), 1)

    def test_bad_streams_leave_no_report(self):
        for change in [
            lambda t, u, c: u["prompt_tokens_details"].update(cached_tokens=257),
            lambda t, u, c: c["choices"][0].update(finish_reason="stop"),
            lambda t, u, c: u.update(completion_tokens=63),
            lambda t, u, c: u["completion_tokens_details"].update(reasoning_tokens=False),
            lambda t, u, c: t.update(token_sha256="a" * 64, token_sha="a" * 12),
            lambda t, u, c: t.update(token_ids=[True] * 64),
            lambda t, u, c: t.update(sampling="sample"),
            lambda t, u, c: t.update(enable_thinking=True),
            lambda t, u, c: t.update(tokens_per_second=64),
            lambda t, u, c: t.update(prefill_seconds=float("nan")),
        ]:
            with self.subTest(change=change):
                self.change = change
                self.invoke("capture", self.first, "--sizes", 4, expected=1)
                self.assertFalse(self.first.exists())

    def test_mismatches_never_print_partial_comparison(self):
        self.invoke("capture", self.first)
        for field, value in [("token_sha256", "a" * 64), ("answer_sha256", "b" * 64), ("prompt_sha256", "c" * 64),
                             ("prompt_tokens", 65537), ("cached_tokens", 15), ("cached_tokens", 257),
                             ("generated_tokens", 63),
                             ("finish_reason", "stop"), ("wall_s", float("inf")), ("ttft_s", 9),
                             ("prefill_s", True), ("decode_s", 0), ("model_sha256", "d" * 64), ("seed", 0),
                             ("sizes", [64, 4]), ("settings", {"temperature": 1})]:
            with self.subTest(field=field):
                report = json.loads(self.first.read_text())
                target = report if field in report else report["rows"][-1]
                target[field] = value
                self.second.write_text(json.dumps(report))
                self.invoke("compare", self.first, self.second, expected=1)

    def test_redacted_errors(self):
        self.http.side_effect = bench.client.ApiError("private body and private URL")
        self.invoke("capture", self.first, expected=2)
        self.assertFalse(self.first.exists())
        self.first.write_text("private invalid JSON")
        self.invoke("compare", self.first, self.second, expected=2)


if __name__ == "__main__":
    unittest.main()
