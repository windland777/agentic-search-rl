"""A one-token action head sampled from Qwen's original LM projection."""

from functools import lru_cache
from pathlib import Path
import os
import time

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    WANDB_MODE="disabled",
)
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from policy_lab import CODES, INSTRUCTION

MODEL = Path.home() / "models" / "Qwen3-1.7B"


def pack(prompts, actions, pad):
    """Right pad after one assistant token. Never supervise the observation prefix."""
    if not prompts or len(prompts) != len(actions) or any(not p for p in prompts):
        raise ValueError("Empty or unpaired prompt")
    width = max(map(len, prompts)) + 1
    if width > 512:
        raise ValueError("Context exceeds 512 tokens, refusing truncation")
    ids = []
    mask = []
    for tokens, action in zip(prompts, actions, strict=True):
        n = width - len(tokens) - 1
        ids.append([*tokens, action, *([pad] * n)])
        mask.append([0] * len(tokens) + [1] + [0] * n)
    return ids, mask


class Qwen:
    instruction = INSTRUCTION

    def __init__(self, model_dir=MODEL, micro=8):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is required for this training profile")
        if torch.cuda.mem_get_info()[0] < (12 << 30):
            raise RuntimeError("Need 12 GiB free for this profile")
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.micro = micro
        backbone = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        backbone.config.use_cache = False
        letters = [self.tok.encode(x, add_special_tokens=False) for x in CODES]
        if any(len(ids) != 1 for ids in letters):
            raise ValueError("Expected one token per action")
        self.letters = [ids[0] for ids in letters]
        self.head = backbone.lm_head.weight.detach()[self.letters].float()
        self.model = get_peft_model(
            backbone,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
        # Eval mode keeps the sampling and optimization networks identical. No
        # dropout is used. Training passes still have gradients enabled.
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.params or any(
            "lora_" not in k
            for k, p in self.model.named_parameters()
            if p.requires_grad
        ):
            raise ValueError("Only low-rank adapters may be trained")
        self.counters = dict(forward_tokens=0, states=0)

    @lru_cache(maxsize=8192)
    def encode(self, state):
        msg = [
            {"role": "system", "content": self.instruction},
            {"role": "user", "content": state.text},
        ]
        tokens = self.tok.apply_chat_template(
            msg,
            tokenize=True,
            enable_thinking=False,
            return_dict=False,
            add_generation_prompt=True,
        )
        if not 0 < len(tokens) < 512:
            raise ValueError("No valid assistant boundary")
        return tuple(tokens)

    def training_batch(self, batch):
        prompts = [self.encode(s) for s, k in batch]
        actions = [self.letters[CODES.index(k)] for s, k in batch]
        ids, mask = pack(prompts, actions, self.tok.pad_token_id)
        # One nonzero mask position per row. Index into the original LM head
        # using the hidden state immediately before that position.
        pos = [row.index(1) for row in mask]
        if any(k not in s.allowed for s, k in batch) or any(
            sum(row) != 1 for row in mask
        ):
            raise ValueError("Invalid response mask or action")
        return ids, mask, pos

    def logprobs(self, states, temperature=1.0, targets=None):
        if targets is None:
            targets = [s.allowed[0] for s in states]
        ids, _, pos = self.training_batch(list(zip(states, targets, strict=True)))
        # Drop the last column before forward. Where earlier response tokens
        # remain in shorter rows they are masked and replaced by padding.
        lengths = torch.tensor(pos, device="cuda")
        x = torch.tensor(ids, device="cuda")[:, :-1]
        valid = torch.arange(x.size(1), device="cuda")[None, :] < lengths[:, None]
        x = x.masked_fill(~valid, self.tok.pad_token_id)
        h = (
            self.model.get_base_model()
            .model(input_ids=x, attention_mask=valid.long(), use_cache=False)
            .last_hidden_state
        )
        scores = torch.nn.functional.linear(
            h[torch.arange(len(states), device="cuda"), lengths - 1].float(), self.head
        )
        legal = torch.tensor(
            [[k in s.allowed for k in CODES] for s in states], device="cuda"
        )
        self.counters["forward_tokens"] += sum(pos)
        self.counters["states"] += len(states)
        return (scores / temperature).masked_fill(~legal, -1e9).log_softmax(-1)

    @torch.no_grad()
    def sample(self, states, temperature):
        # Equal prompts share a forward pass, not a random draw.
        if not states:
            return []
        start = time.perf_counter()
        unique = list(dict.fromkeys(states))
        scores = {}
        for i in range(0, len(unique), self.micro):
            part = unique[i : i + self.micro]
            probs = self.logprobs(part, temperature or 1.0)
            scores.update(zip(part, probs.unbind(0), strict=True))
        dist = torch.stack([scores[s] for s in states])
        choices = (
            dist.argmax(-1)
            if temperature is None
            else torch.multinomial(dist.exp(), 1).squeeze(1)
        )
        labels = choices.tolist()
        logs = dist.tolist()
        cost = round(1000 * (time.perf_counter() - start), 4)
        return [
            dict(
                state=s,
                letter=CODES[k],
                tokens=len(self.encode(s)) + 1,
                probability=float(torch.tensor(log[k]).exp()),
                old=log,
                model_ms=cost,
            )
            for s, k, log in zip(states, labels, logs, strict=True)
        ]

    def weights(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(
                self.model, save_embedding_layers=False
            ).items()
        }

    def restore(self, source):
        data = (
            load_file(str(source / "adapter_model.safetensors"))
            if isinstance(source, Path)
            else source
        )
        set_peft_model_state_dict(self.model, data)
        result = self.weights()
        if result.keys() != data.keys() or not all(
            torch.equal(result[k], v) for k, v in data.items()
        ):
            raise RuntimeError("Adapter restore mismatch")

    def save(self, out):
        out.mkdir(parents=True, exist_ok=False)
        save_file(
            self.weights(),
            str(out / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        cfg = self.model.peft_config["default"]
        cfg.inference_mode = True
        try:
            cfg.save_pretrained(out)
        finally:
            cfg.inference_mode = False

    def alignment(self, state, action):
        ids, mask, pos = self.training_batch([(state, action)])
        pieces = self.tok.convert_ids_to_tokens(ids[0])
        return {
            "code": action,
            "answer_start": pos[0],
            "rows": [
                {
                    "offset": i,
                    "token_id": v,
                    "token": tok,
                    "role": "assistant" if flag else "context",
                    "response_mask": flag,
                }
                for i, (tok, v, flag) in enumerate(
                    zip(pieces, ids[0], mask[0], strict=True)
                )
            ],
        }
