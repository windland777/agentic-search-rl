"""OpenAI-compatible chat policy. Explicit local endpoint only."""

import json
import urllib.request
from urllib.parse import urlparse


def local_policy(endpoint, model):
    if urlparse(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("local endpoint required")
    instruction = (
        "Choose search(query), open_document(ids), clarify(attribute=region), verify(), "
        "answer(value) or abstain(). Return JSON with action and parameters. "
        "Use only observed evidence. At most six tool calls and one clarification."
    )

    def decide(question, history):
        body = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps([question, history])},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.load(response)
            message = payload["choices"][0]["message"]["content"]
            tokens = (payload.get("usage") or {}).get("total_tokens")
        choice = json.loads(message)
        return choice["action"], choice["parameters"], tokens

    decide.uses_model = True
    return decide
