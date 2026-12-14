#!/usr/bin/env python3
"""Capture a single stream per prompt size on a running TensorFold server, or compare two captures offline."""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import client  # noqa: E402

SIZES = (4, 64, 256)
LIMIT = 64
SETTINGS = dict(max_tokens=LIMIT, temperature=0.0, thinking=False, stream=True, return_token_ids=True)


class Rejected(Exception):
    """A fixed, public diagnostic. Server and file contents must never appear in errors."""


def require(condition, message):
    if not condition:
        raise Rejected(message)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt(seed, size):
    # Fixed estimate keeps the same input across servers without /tokenize or environment overrides.
    prose = client.filler_units(client.sentence, size * 1024, seed * 1024 + size, 4.4)
    return (f"{size} Ki, run {seed}\n" + " ".join(prose)
            + "\n\nContinue the story in the same style for at least 300 words.")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def metrics(row):
    return (row["wall_s"], row["ttft_s"], (row["prompt_tokens"] - row["cached_tokens"]) / row["prefill_s"],
            (LIMIT - 1) / row["decode_s"])


def check_row(row, size, prompt_sha):
    require(row["size_ki"] == size and type(row["size_ki"]) is int and row["prompt_sha256"] == prompt_sha,
            "prompt or size differs from the seeded workload")
    n, cached = row["prompt_tokens"], row["cached_tokens"]
    require(type(n) is int and size * 512 <= n <= size * 2048, "missing or unexpected prompt count")
    require(type(cached) is int and 0 <= cached <= 256, "expected 0-256 cached tokens, try a fresh seed on both runs")
    require(type(row["generated_tokens"]) is int and row["generated_tokens"] == LIMIT
            and row["finish_reason"] == "length", "expected 64 generated tokens and a length finish")
    for key in ("answer_sha256", "token_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", row[key]), "missing or invalid reply digest")
    require(all(positive(row[key]) for key in ("wall_s", "ttft_s", "prefill_s", "decode_s"))
            and row["ttft_s"] <= row["wall_s"] and row["prefill_s"] + row["decode_s"] <= row["wall_s"] + 0.05
            and all(map(positive, metrics(row))), "invalid timing data")


def measure(seed, size):
    text = prompt(seed, size)
    # Only replace the client module's clock for this single-threaded request.
    clock = client.time
    try:
        client.time = SimpleNamespace(time=time.perf_counter)
        reply = client.chat([{"role": "user", "content": text}], **SETTINGS)
    finally:
        client.time = clock
    tf, usage = reply.tensorfold, reply.usage
    require(tf["sampling"] == "greedy" and tf["enable_thinking"] is False
            and not reply.reasoning and not reply.tool_calls and reply.content.strip()
            and "compaction" not in tf and not tf.get("loop", {}).get("stopped"),
            "expected a greedy text reply with thinking off and no compaction or loop stop")
    row = dict(size_ki=size, prompt_sha256=sha(text), prompt_tokens=reply.prompt_tokens,
               cached_tokens=reply.cached_tokens, generated_tokens=usage["completion_tokens"],
               finish_reason=reply.finish_reason, answer_sha256=sha(reply.content), token_sha256=tf["token_sha256"],
               wall_s=reply.seconds, ttft_s=reply.first_token_s, prefill_s=reply.prefill_seconds, decode_s=tf["seconds"])
    check_row(row, size, row["prompt_sha256"])
    reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
    require(type(usage["total_tokens"]) is int and usage["total_tokens"] == reply.prompt_tokens + LIMIT
            and type(reasoning) is int and reasoning == 0, "inconsistent token usage")
    ids = tf["token_ids"]
    require(isinstance(ids, list) and len(ids) == LIMIT and all(type(i) is int and 0 <= i < 2**32 for i in ids)
            and sha(",".join(map(str, ids))) == tf["token_sha256"] and tf["token_sha256"][:12] == tf["token_sha"],
            "token IDs and server digests disagree")
    require(positive(tf["tokens_per_second"])
            and math.isclose(tf["tokens_per_second"] * tf["seconds"], LIMIT - 1, abs_tol=1e-4),
            "invalid server decode rate")
    return row


def check_sizes(sizes):
    require(isinstance(sizes, list) and sizes and all(type(n) is int and n in SIZES for n in sizes)
            and len(set(sizes)) == len(sizes), "choose each size only once from 4, 64, 256 Ki")


def capture(path, seed, sizes):
    check_sizes(sizes)
    if path.exists():
        raise FileExistsError
    model = client.model_id()
    require(isinstance(model, str) and model.strip(), "missing model ID")
    report = dict(version=1, model_sha256=sha(model), settings=SETTINGS, seed=seed, sizes=sizes,
                  rows=[measure(seed, size) for size in sizes])
    with path.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Captured {len(sizes)} request(s). Use compare with a second capture of the same workload.")


def load(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report.pop("rows")
    sizes, seed = report["sizes"], report["seed"]
    check_sizes(sizes)
    require(type(seed) is int and type(report["version"]) is int and report["version"] == 1
            and re.fullmatch("[0-9a-f]{64}", report["model_sha256"])
            and json.dumps(report["settings"], sort_keys=True) == json.dumps(SETTINGS, sort_keys=True)
            and isinstance(rows, list) and len(rows) == len(sizes), "invalid capture controls or missing rows")
    for size, row in zip(sizes, rows):
        check_row(row, size, sha(prompt(seed, size)))
    return report, rows


def compare(first, second):
    a, left = load(first)
    b, right = load(second)
    require(a == b, "model, seed, sizes or controls differ")
    lines = []
    for x, y in zip(left, right):
        require(x["prompt_tokens"] == y["prompt_tokens"] and x["cached_tokens"] == y["cached_tokens"],
                "prompt or cached token counts differ")
        require(x["answer_sha256"] == y["answer_sha256"] and x["token_sha256"] == y["token_sha256"],
                "reply text or generated token IDs differ")
        for label, row in (("A", x), ("B", y)):
            wall, ttft, prefill, decode = metrics(row)
            lines.append(f"{row['size_ki']:>4} {label:>4} {row['prompt_tokens']:>8} {row['cached_tokens']:>7} "
                         f"{row['generated_tokens']:>5} {wall:>10.3f} {ttft:>10.3f} {prefill:>14.1f} {decode:>13.2f}")
        changes = [v / u - 1 for u, v in zip(metrics(x), metrics(y))]
        require(all(math.isfinite(d * 100) for d in changes), "invalid relative change")
        lines.append(f"{'change':>32} " + " ".join(f"{d:>+{w}.1%}" for d, w in zip(changes, (10, 10, 14, 13))))
    print("One observation per size. Change = B (second file) relative to A (first file).")
    print("Lower wall and TTFT are better. Higher uncached prefill and decode rates are better.")
    print("  Ki  run   prompt  cached reply     wall s     TTFT s  prefill tok/s  decode tok/s")
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture", help="measure a running server and write a new JSON file")
    record.add_argument("file", type=Path)
    record.add_argument("--seed", type=int, default=42, help="prose seed, identical for both captures (default 42)")
    record.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=[4, 64],
                        help="nominal prompt sizes in Ki tokens (default 4 64)")
    diff = commands.add_parser("compare", help="compare two matching captures offline")
    diff.add_argument("first", type=Path)
    diff.add_argument("second", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            capture(args.file, args.seed, args.sizes)
        else:
            compare(args.first, args.second)
        return client.PASS
    except Rejected as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        return client.FAIL
    except FileExistsError:
        print("Choose a new capture file. Existing files are never overwritten.", file=sys.stderr)
    except client.ApiError:
        print("Request failed. Check the server, API_URL and authentication.", file=sys.stderr)
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError,
            AttributeError, OverflowError, RecursionError):
        print("Cannot read or write a capture, or missing or invalid TensorFold data.", file=sys.stderr)
    return client.CANNOT_RUN


if __name__ == "__main__":
    client.run(main)
