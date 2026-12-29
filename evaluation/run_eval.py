import argparse
import csv
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from evaluation.setup import SETUPS

DATA = Path("evaluation/datasets")
SEED = 42


# ---------- 1. load and sample the questions ----------
def read_jsonl(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_items(n):
    rng = random.Random(SEED)  # same seed = same questions in every setup
    items = []

    for row in rng.sample(read_jsonl("gsm8k.jsonl"), n):
        items.append({
            "category": "math",
            "prompt": row["question"] + "\n\nSolve step by step. End with 'Final answer: <number>'.",
            "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
        })

    for row in rng.sample(read_jsonl("mmlu.jsonl"), n):
        options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", row["choices"]))
        items.append({
            "category": "general",
            "prompt": f"{row['question']}\n\n{options}\n\nAnswer with only the letter A, B, C or D.",
            "gold": "ABCD"[row["answer"]],
        })

    for row in rng.sample(read_jsonl("humaneval.jsonl"), n):
        items.append({
            "category": "code",
            "prompt": "Complete this Python function. Reply with the full function in a ```python block.\n\n" + row["prompt"],
            "gold": None,
            "base": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })
    return items


# ---------- 2. graders ----------
def strip_think(text):
    return text.split("</think>")[-1]  # drop DeepSeek's reasoning


def grade_math(item, reply):
    text = strip_think(reply)
    match = re.search(r"final answer:?\s*\$?(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
    if match:
        found = match.group(1)
    else:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
        if not numbers:
            return False
        found = numbers[-1]
    try:
        return float(found.replace(",", "")) == float(item["gold"])
    except ValueError:
        return False


def grade_general(item, reply):
    text = strip_think(reply)
    match = re.search(r"answer(?: is|:)\s*\(?([A-D])\b", text, re.IGNORECASE)
    if not match:
        match = re.search(r"\b([A-D])\b", text)
    return bool(match) and match.group(1).upper() == item["gold"]


def grade_code(item, reply):
    text = strip_think(reply)
    block = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    code = block.group(1) if block else text
    program = item["base"] + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(program)
        path = f.name
    try:
        result = subprocess.run([sys.executable, path], capture_output=True, timeout=10)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False


GRADERS = {"math": grade_math, "general": grade_general, "code": grade_code}


# ---------- 3. RAM monitor (only llama-swap's children) ----------
class RamMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        total = 0
        for proc in psutil.process_iter(["name"]):
            if "llama-swap" in (proc.info["name"] or "").lower():
                for child in proc.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except psutil.Error:
                        pass
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read())
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        return self.peak / 1024**3  # bytes -> GB


# ---------- 4. run everything ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("setup", choices=SETUPS.keys())
    parser.add_argument("--n", type=int, default=10, help="questions per category")
    args = parser.parse_args()

    run_setup = SETUPS[args.setup]
    items = build_items(args.n)
    rows = []

    monitor = RamMonitor()
    monitor.start()
    for i, item in enumerate(items, 1):
        start = time.perf_counter()
        model, reply = run_setup(item)
        seconds = time.perf_counter() - start
        correct = GRADERS[item["category"]](item, reply)
        rows.append({"category": item["category"], "model": model,
                     "seconds": round(seconds, 2), "correct": int(correct)})
        print(f"[{i}/{len(items)}] {item['category']:8} -> {model:9} {seconds:6.1f}s  {'OK' if correct else 'WRONG'}")
    peak_gb = monitor.stop()

    out = Path(f"evaluation/results_{args.setup}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== {args.setup} ===")
    for cat in ("math", "code", "general"):
        group = [r for r in rows if r["category"] == cat]
        acc = 100 * sum(r["correct"] for r in group) / len(group)
        med = statistics.median(r["seconds"] for r in group)
        print(f"{cat:8} accuracy {acc:5.1f}%   median latency {med:5.1f}s")
    overall = 100 * sum(r["correct"] for r in rows) / len(rows)
    print(f"overall accuracy {overall:.1f}%   peak RAM {peak_gb:.2f} GB   accuracy per GB {overall / peak_gb:.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()