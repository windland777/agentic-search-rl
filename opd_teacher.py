"""Local text-only Qwen teacher. A separate interpreter keeps both Transformers versions intact."""

import json
import sys
import subprocess
import hashlib
from pathlib import Path
from sciq_policy import INSTRUCTION, READ, ANSWERS

ORDER = ANSWERS + READ


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def payload(state):
    if state.allowed not in (ANSWERS, ORDER) or state.text.endswith(
        "E. Read next result"
    ) != (READ in state.allowed):
        raise ValueError("Inconsistent SciQ action menu")
    return {"text": state.text, "allowed": state.allowed}


def letters(tok):
    result = []
    for action in ORDER:
        ids = tok.encode(action, add_special_tokens=False)
        if len(ids) != 1 or tok.decode(ids) != action:
            raise ValueError(f"Action {action} must be a single token")
        result.append(ids[0])
    if len(set(result)) != len(result):
        raise ValueError("Overlapping action tokens")
    return result


class Teacher:
    def __init__(self, executable, model):
        self.proc = subprocess.Popen(
            [str(executable), "-Bu", str(Path(__file__).resolve()), str(model)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
        )
        try:
            self.info = self.receive()
            if self.info["instruction"] != INSTRUCTION or self.info["order"] != ORDER:
                raise RuntimeError("Teacher instruction or vocabulary mismatch")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def receive(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Teacher worker exited ({self.proc.poll()})")
        return json.loads(line)

    def score(self, states):
        batch = [payload(s) for s in states]
        print(json.dumps(batch), file=self.proc.stdin, flush=True)
        answer = self.receive()
        if answer["keys"] != [fingerprint(s.allowed + s.text) for s in states] or len(
            answer["logits"]
        ) != len(states):
            raise RuntimeError("Out-of-order teacher response")
        self.peak = answer["allocated_gib"]
        self.reserved = answer["reserved_gib"]
        return answer["logits"]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.proc.stdout.close()


def worker(model_path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from policy_lab import State

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    codes = letters(tok)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
        .to("cuda")
    )
    head = model.get_output_embeddings().weight[codes].float()

    def encode(text):
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": text},
        ]
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if not 0 < len(ids) < 512:
            raise ValueError("Invalid teacher prompt length")
        return ids

    print(
        json.dumps(
            dict(
                model=str(model_path),
                model_class=type(model).__name__,
                ids=codes,
                order=ORDER,
                instruction=INSTRUCTION,
                transformers=transformers.__version__,
                torch=torch.__version__,
                suffix=tok.decode(encode("probe")[-12:]),
            )
        ),
        flush=True,
    )
    with torch.inference_mode():
        for line in sys.stdin:
            batch = [payload(State(**item)) for item in json.loads(line)]
            prompts = [encode(item["text"]) for item in batch]
            lengths = torch.tensor(list(map(len, prompts)), device="cuda")
            width = max(map(len, prompts))
            tokens = torch.tensor(
                [ids + [tok.pad_token_id] * (width - len(ids)) for ids in prompts],
                device="cuda",
            )
            mask = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
            hidden = model.model(
                input_ids=tokens, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state
            last = hidden[torch.arange(len(batch), device="cuda"), lengths - 1]
            logits = torch.nn.functional.linear(last.float(), head).tolist()
            del hidden, last
            print(
                json.dumps(
                    dict(
                        logits=logits,
                        keys=[fingerprint(x["allowed"] + x["text"]) for x in batch],
                        allocated_gib=round(
                            torch.cuda.max_memory_allocated() / 2**30, 3
                        ),
                        reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    worker(sys.argv[1])
