import json 
import requests
import yaml


ROUTER_URL = "http://localhost:8080/v1/chat/completions"
path = "config/routes.yaml"

def load_routes():
    with open(path,"r",encoding="utf-8") as f:
        return yaml.safe_load(f)["routes"]


TASK_INSTRUCTION = """
You are a helpful assistant designed to find the best suited route.
You are provided with route description within <routes></routes> XML tags:
<routes>

{routes}

</routes>

<conversation>

{conversation}

</conversation>
"""

FORMAT_PROMPT = """
Your task is to decide which route is best suit with user intent on the conversation in <conversation></conversation> XML tags.  Follow the instruction:
1. If the latest intent from user is irrelevant or user intent is full filled, response with other route {"route": "other"}.
2. You must analyze the route descriptions and find the best match route for user latest intent. 
3. You only response the name of the route that best matches the user's request, use the exact name in the <routes></routes>.

Based on your analysis, provide your response in the following JSON formats if you decide to match any route:
{"route": "route_name"} 
"""


def build_prompt(routes:list , user_message:str):
    conversation = [{"role":"user","content":user_message}]
    filled = TASK_INSTRUCTION.format(
        routes = json.dumps(routes),
        conversation=json.dumps(conversation),
    )
    return filled + FORMAT_PROMPT

def classify(user_message:str): 
    prompt = build_prompt(load_routes() , user_message )
    payload = {
        "model":"router",
        "messages":[{"role":"user","content":prompt}],
        "temperature": 0,
        "max_tokens": 50,
    }
    response = requests.post(ROUTER_URL, json=payload, timeout=60)
    if response.status_code != 200:
     print("server said:", response.text)
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"]
    print("raw router output:", text)
    try:
        return json.loads(text)["route"]
    except (json.JSONDecodeError,KeyError):
        return "other"


classify("give me code to add two number")