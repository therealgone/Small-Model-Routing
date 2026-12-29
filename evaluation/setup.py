from router.client import ask_model
def run_baseline(item):
    return "baseline", ask_model("baseline", item["prompt"])   # always the 7B

def run_oracle(item):
    model = ORACLE_MAP[item["category"]]                       # math, code or general
    return model, ask_model(model, item["prompt"])

def run_routed(item):
    route = classify(item["prompt"])                           # Arch-Router decides
    model = pick_model(route)                                  # from selector.py
    return model, ask_model(model, item["prompt"])

SETUPS = {
    "baseline": run_baseline,
    "routed": run_routed,
    "oracle": run_oracle,
}

ORACLE_MAP = {"math": "math", "code": "code", "general": "general"}