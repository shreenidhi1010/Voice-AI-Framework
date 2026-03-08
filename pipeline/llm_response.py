import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

def get_llm_response(prompt):

    payload = {
        "model": "phi3",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(OLLAMA_URL, json=payload)

    return response.json()["response"]
