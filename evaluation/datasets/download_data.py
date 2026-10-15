from datasets import load_dataset

gsm8k = load_dataset("openai/gsm8k", "main", split="test")
mmlu = load_dataset("cais/mmlu", "all", split="test")
humaneval = load_dataset("openai/openai_humaneval", split="test")

gsm8k.to_json("evaluation/datasets/gsm8k.jsonl")
mmlu.to_json("evaluation/datasets/mmlu.jsonl")
humaneval.to_json("evaluation/datasets/humaneval.jsonl")

print(len(gsm8k), len(mmlu), len(humaneval))