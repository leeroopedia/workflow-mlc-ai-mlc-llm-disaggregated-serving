#!/usr/bin/env python3
"""Test client for the disaggregated serving router.

Sends completion requests to the router endpoint and displays responses.
Supports both streaming and non-streaming modes.

Usage:
    # Streaming request (default):
    python scripts/test_client.py --prompt "What is machine learning?"

    # Non-streaming request:
    python scripts/test_client.py --prompt "Explain Python generators" --no-stream

    # Custom router URL:
    python scripts/test_client.py --url http://localhost:9123 --prompt "Hello!"

    python scripts/test_client.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def send_streaming_request(url: str, prompt: str, max_tokens: int) -> None:
    """Send a streaming completion request and print tokens as they arrive."""
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.7,
    }

    logger.info("Sending streaming request to %s/v1/completions", url)
    logger.info("Prompt: %s", prompt)
    print("\n--- Response ---")

    with requests.post(
        f"{url}/v1/completions",
        json=payload,
        stream=True,
        headers={"Content-Type": "application/json"},
        timeout=3600,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8")
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                data = json.loads(data_str)
                if data.get("choices"):
                    text = data["choices"][0].get("text", "")
                    print(text, end="", flush=True)

    print("\n--- End ---\n")


def send_non_streaming_request(url: str, prompt: str, max_tokens: int) -> None:
    """Send a non-streaming completion request and print the full response."""
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": 0.7,
    }

    logger.info("Sending non-streaming request to %s/v1/completions", url)
    logger.info("Prompt: %s", prompt)

    response = requests.post(
        f"{url}/v1/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=3600,
    )
    response.raise_for_status()
    data = response.json()

    print("\n--- Response ---")
    if data.get("choices"):
        for choice in data["choices"]:
            print(f"[Choice {choice.get('index', 0)}] {choice.get('text', '')}")
            print(f"  Finish reason: {choice.get('finish_reason', 'N/A')}")
    if data.get("usage"):
        usage = data["usage"]
        print(f"\nUsage: {json.dumps(usage, indent=2)}")
    print("--- End ---\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000",
        help='Router URL (default: "http://127.0.0.1:8000")',
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What is disaggregated serving in the context of LLM inference?",
        help="Prompt to send to the model",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Disable streaming mode",
    )

    args = parser.parse_args()

    if args.no_stream:
        send_non_streaming_request(args.url, args.prompt, args.max_tokens)
    else:
        send_streaming_request(args.url, args.prompt, args.max_tokens)


if __name__ == "__main__":
    main()
