"""Run on a fresh exclusive Qwen4 server with parking, 2048 chunks and --early-prefix-mark."""
import os

from reasoning_server_test import ask


def main():
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve GPU first")
    # One shared prefix below 8192. The second branch has never been seen.
    context = "Reference notes follow.\n" + " green" * 6800
    for i, word in enumerate(("APPLE", "PLUM", "MANGO")):
        messages = [{"role": "system", "content": context},
                    {"role": "user", "content": f"Return exactly {word} and nothing else."}]
        answer, stats = ask(messages, enable_thinking=False, max_tokens=16,
                            reasoning_budget="unlimited")
        print("branch", i, stats["cached"], stats["seconds"], flush=True)
        assert answer["content"].strip() == word
        if i == 0:
            assert stats["cached"] == 0
        elif i == 1:
            assert stats["cached"] == 6144
        else:
            assert stats["cached"] >= 6144


if __name__ == "__main__":
    main()
