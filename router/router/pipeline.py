from router.classifier import classify
from router.selector import pick_model
from router.client import ask_model

def ans(qustion:str):
    route = classify(qustion)
    model = pick_model(route)
    print(f"routed to: {route} -> {model}")
    return ask_model(model,qustion)


ans("Wrtie me a python function to add two list")