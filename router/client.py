import requests

LLAMA_SWAP_URL = "http://localhost:8080/v1/chat/completions"

def ask_model(model: str , prompt:str , max_token: int = 2024):
    payload = {
        "model":model,
        "messages":[{"role":"user","content":prompt}],
        "temperature": 0,
        "max_token":max_token,
    }
    respons = requests.post(LLAMA_SWAP_URL,json = payload,timeout=1200)
    respons.raise_for_status()
    return respons.json()["choices"][0]["message"]["content"]


