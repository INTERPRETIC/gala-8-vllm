# SPDX-License-Identifier: Apache-2.0
"""Serial OpenAI API checks. Use an idle server for per-request metric deltas."""
import base64
import io
import json
import os
import random
import re
import sys
import time

import requests
from PIL import Image

BASE = os.environ.get("GALA_URL", "http://127.0.0.1:8000")
MODEL = os.environ.get("SERVED_NAME", "gala-8")


def post(path, **body):
    response = requests.post(BASE + path, json=dict(model=MODEL, **body), timeout=5400)
    if not response.ok:
        raise RuntimeError(response.status_code, response.text[:512])
    return response.json()


def metrics():
    response = requests.get(BASE + "/metrics", timeout=10)
    response.raise_for_status()
    result = {}
    for line in response.text.splitlines():
        if line.startswith("vllm:"):
            name = line.split()[0].split("{")[0]
            if name.endswith(("_sum", "_count", "_total")):
                result[name] = result.get(name, 0) + float(line.split()[-1])
    return result


def chat(content):
    return dict(messages=[dict(role="user", content=content)], reasoning_effort="none")


def check(name, prompt, limit=1024):
    print("Starting", name, time.strftime("%FT%T%z"), flush=True)
    before = metrics()
    start = time.monotonic()
    data = post("/v1/chat/completions", **chat(prompt), temperature=0, max_tokens=limit,
                return_token_ids=True)
    elapsed = time.monotonic() - start
    choice = data["choices"][0]
    text = choice["message"]["content"] or ""
    usage = data["usage"]
    count = usage["prompt_tokens"]
    generated = usage["completion_tokens"]
    ids = choice.get("token_ids") or post("/tokenize", prompt=text)["tokens"]
    tail = ids[-200:]
    loop = any(tail[i:i+k] * 4 == tail[i:i+4*k] for k in range(2, 51)
               for i in range(len(tail) - 4*k + 1))
    for _ in range(30):
        after = metrics()
        delta = {k: v - before.get(k, 0) for k, v in after.items()}
        if delta.get("vllm:request_prefill_time_seconds_count", 0) > 0:
            break
        time.sleep(0.2)
    prefill = delta.get("vllm:request_prefill_time_seconds_sum", 0)
    decode = delta.get("vllm:request_decode_time_seconds_sum", 0)
    cached = delta.get("vllm:prompt_tokens_cached_total", 0)
    print(json.dumps(dict(
        name=name, prompt=count, generated=generated, cached=cached,
        requests=delta.get("vllm:request_prefill_time_seconds_count"),
        seconds=elapsed, prefill_s=prefill, decode_s=decode,
        prefill_tps=(count - cached) / prefill if prefill else None,
        decode_tps=(generated - 1) / decode if decode else None,
        finish=choice["finish_reason"], tail_checked=len(tail), loop=loop, answer=text,
    ), ensure_ascii=False), flush=True)
    assert delta.get("vllm:request_prefill_time_seconds_count") == 1 and prefill > 0
    assert text.strip() and not loop and not re.search(r"\bnan\b|\ufffd", text, re.I)
    return count, text


def short_tests():
    for i, (prompt, expected) in enumerate([
        ("A chef makes 7 trays of 12 rolls and sells 29 rolls. How many remain?", 55),
        ("Mira has 96 beads. She keeps 12 and splits the rest equally among 7 friends. "
         "How many beads does each friend get?", 12),
        ("An $80 jacket is discounted by 25 percent. Sales tax is 10 percent of the "
         "discounted price. What is the total price in dollars?", 66),
    ], 1):
        _, answer = check(f"math{i}", prompt + " Reply with the number only.")
        assert re.search(rf"\b{expected}\b", answer)
    _, answer = check("Chinese", "In Chinese, name the capital of France and its river.")
    assert "\u5df4\u9ece" in answer and "\u585e\u7eb3" in answer
    check("code", "Write a Python function is_prime(n) that handles all integers. "
          "Include two asserts for edge cases. Return code only.", 1024)
    img = Image.new("RGB", (640, 320), "blue")
    img.paste("red", (0, 0, 320, 320))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    _, answer = check("vision", [
        dict(type="image_url", image_url=dict(url=uri)),
        dict(type="text", text="Which colors are on the left and right halves, in order?"),
    ])
    assert re.search("red.*blue", answer, re.I | re.S)
    check("decode", "Write a short travel story about a botanist who finds an "
          "orchid in the mountains. Include the journey home.", 4096)


def long_test(target):
    rng = random.SystemRandom()
    pin = str(rng.randrange(10000000, 100000000))
    first = f"Survey {rng.randrange(100000, 999999)}. Read these field notes.\n"
    needle = f"\nThe unique archive number of the Silver Heron is {pin}.\n"
    last = "\nWhat is the archive number of the Silver Heron? Reply with only the digits."
    line = ("The morning survey found wet grass along the river bank. "
            "A pair of swallows flew over the bridge and the sky cleared.\n")
    unit = post("/tokenize", prompt=line, add_special_tokens=False)["count"]
    n = (target - 128) // unit
    notes = first + line * (n // 2) + needle + line * (n - n // 2)
    gap = target + 1 - post("/tokenize", **chat(notes + " tree" + last))["count"]
    assert 1 <= gap < 512, gap
    prompt = notes + " tree" * gap + last
    print(f"target={target} expected={pin} depth=50%", flush=True)
    count, answer = check(f"needle_{target}", prompt, 512)
    assert count == target, count
    assert pin in answer


if __name__ == "__main__":
    for test in sys.argv[1:] or ["short"]:
        if test == "short":
            short_tests()
        else:
            long_test(int(test))
        print("PASS", test, flush=True)
