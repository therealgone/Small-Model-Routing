from router.classifier import classify
from router.selector import pick_model
from router.client import ask_model

def ans(qustion:str):
    route = classify(qustion)
    model = pick_model(route)
    return ask_model(model,qustion)

if __name__ == "__main__":
    print(ans("Write a Python function to reverse a string"))