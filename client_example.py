#!/usr/bin/env python3
"""Minimal inference client for Qwen4-35B-A3B-SAMI-AsymQ via llama-server."""

import argparse
import base64
import json
import sys
import urllib.request


def query_model(url: str, prompt: str, max_tokens: int, temperature: float, image_path: str | None) -> dict:
    if image_path:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        user_content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        ]
    else:
        user_content = prompt

    payload = {
        "model": "Qwen4-35B-A3B-SAMI-AsymQ",
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="SAMI-Qwen4 inference client")
    parser.add_argument("--url", default="http://127.0.0.1:8085", help="llama-server base URL")
    parser.add_argument("--prompt", required=True, help="User prompt")
    parser.add_argument("--image", default=None, help="Optional JPEG/PNG image path (requires --mmproj)")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    args = parser.parse_args()

    try:
        res = query_model(args.url, args.prompt, args.max_tokens, args.temperature, args.image)
    except Exception as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(res["choices"][0]["message"].get("content", ""))


if __name__ == "__main__":
    main()
