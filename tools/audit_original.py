"""Run the original code of this repository and print what docs/audit.md says about it.

    python tools/audit_original.py

It reads commit 3a70906 from Git history (a full clone is needed), executes the original files in
memory on random weights, and downloads nothing.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import torch
from torch import nn

COMMIT = "3a70906d3c8a45bd698893c8b1ec7631feb1c4c7"
ROOT = Path(__file__).resolve().parents[1]


def source(name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{name}"], check=True, capture_output=True, text=True).stdout


def run(name: str, **given) -> dict:
    space = {"__name__": "original", **given}
    exec(compile(source(name), name, "exec"), space)
    return space


def outcome(action) -> str:
    try:
        return f"works: {action()}"
    except Exception as exc:
        return f"fails: {type(exc).__name__}: {str(exc)[:90]}"


def report(topic: str, value) -> None:
    print(f"{topic:<66}{value}")


def script_findings() -> None:
    for name in ("configs.py", "data.py", "train.py", "zero_shot.py", "few_shot.py", "count_keyword.py"):
        report(f"{name} alone", outcome(lambda n=name: run(n) and "runs"))
    report("size of one_shot.py", f"{len(source('one_shot.py'))} bytes")
    lines = [x for x in source("data.py").splitlines() if x.startswith("dataset_wmt14 = load_dataset")]
    report("data.py, outside every function", lines[0])


def model_findings() -> dict:
    # model.py imports packages that it never uses
    unused = [m for m in ("functorch", "datasets", "spacy", "tiktoken", "tqdm")]
    stubs = {name: types.ModuleType(name) for name in unused}
    stubs["datasets"].load_dataset = stubs["tqdm"].tqdm = None
    before = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        old = run("model.py")
    finally:
        for name, module in before.items():
            sys.modules.pop(name) if module is None else sys.modules.update({name: module})
    code = source("model.py").split("class Attention", 1)[1]
    report("imported by model.py and not used in it", ", ".join(m for m in unused if f"{m}." not in code and f"{m}(" not in code))

    Transformer, mask_of = old["Transformer"], old["look_ahead_mask_"]
    torch.manual_seed(0)
    model = Transformer(1000, 64, 4, 3, 256, 0.0, 32).eval()
    tokens = torch.randint(0, 1000, (1, 16))
    other = tokens.clone()
    other[0, 10:] = torch.randint(0, 1000, (6,))
    call = next(x.strip() for x in source("train.py").splitlines() if "logits = model(" in x)
    report("the call in train.py", call)
    with torch.no_grad():
        for label, mask in (("as in training, without a mask", None), ("with the mask of zero_shot.py", mask_of(16))):
            change = (model(tokens, mask) - model(other, mask))[0, :10].abs().max()
            report(f"tokens 10-15 change logits 0-9, {label}", f"{change:.3f}")

        block = model.decoder[0]
        x = torch.randn(2, 16, 64)
        att = block.self_attention
        q, k, v = (w(x).view(2, 16, 4, 16).transpose(1, 2) for w in (att.w_q, att.w_k, att.w_v))
        expected = att.w_o(nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 16, 64))
        report("masked attention against PyTorch, largest difference", f"{(att(x, x, x, mask_of(16)) - expected).abs().max():.1e}")
        inner = block.layer_norm1(x + att(x, x, x, None))
        post = block.layer_norm2(inner + block.ffn(inner))
        report("LayerNorm after each part (GPT-2 and GPT-3: before)", bool(torch.equal(block(x), post)))
    report("DecoderStack, constructor", outcome(lambda: type(old["DecoderStack"](2, 64, 4, 0.0)).__name__))
    report("33 tokens in a model for 32", outcome(lambda: tuple(model(torch.zeros(1, 33, dtype=torch.long)).shape)))

    real = Transformer(100277, 768, 12, 1, 3072, 0.1, 256)
    count = {name: sum(p.numel() for p in m.parameters()) for name, m in (("all", real), ("block", real.decoder[0]))}
    report("parameters of the trained configuration", f"{count['all'] + 11 * count['block']:,}")
    report("output layer shares the token embedding", real.fc_out.weight is real.token_embedding.emb.weight)
    with torch.no_grad():
        scaled = real.token_embedding(torch.arange(5000)[None]).std()
    report("spread at the start: tokens, positions", f"{scaled:.1f}, {real.pos_encoding.pos_emb.weight.std():.2f}")
    return old


def sampling_findings() -> None:
    """The filter is copied from zero_shot.py; only the scores are made up."""
    text = source("zero_shot.py")
    line = next(x.strip() for x in text.splitlines() if "scatter_" in x)
    report("the top-k filter", line)
    torch.manual_seed(1)
    for highest in (5, 10, 15):
        scores = torch.randn(1, 100277, dtype=torch.float64) - 3
        scores[0, torch.randperm(100277)[:50]] = torch.linspace(highest - 4, highest, 50, dtype=torch.float64)
        values, indices = torch.topk(scores, k=50)
        space = {"torch": torch, "next_token_logits": scores, "indices": indices, "values": values}
        exec(line, space)
        chance = torch.softmax(space["probs"], dim=-1)
        report(f"probability outside the top 50, highest score {highest}", f"{100 * (1 - chance[0, indices[0]].sum()):.3g}%")
    report("the returned text", next(x.strip() for x in text.splitlines() if "return tokenizer.decode" in x))


def data_findings() -> None:
    """The dataset class alone, with a made-up tokenizer that returns the numbers in the text."""
    body = source("data.py").split("# --- Load dataset")[0]
    space = {"Dataset": torch.utils.data.Dataset, "torch": torch}
    exec(compile(body, "data.py", "exec"), space)
    numbers = types.SimpleNamespace(n_vocab=100, encode=lambda text: [int(x) for x in text.split()])
    inputs, targets = space["GPT3Dataset"](["1 2 999 -5", "6 7 8 9"], numbers, 8)[0]
    report("the invalid tokens 999 and -5 of a vocabulary of 100 become", f"{inputs[2]}, {inputs[3]}")
    report("two texts in one sequence, separator between them", f"{'none' if inputs.tolist()[4:6] == [6, 7] else 'yes'}")
    report("the loss", next(x.strip() for x in source("train.py").splitlines() if x.startswith("criterion")))
    report("a seed in data.py or train.py", any("seed" in source(n) for n in ("data.py", "train.py")))
    report("a validation set in data.py or train.py", any("valid" in source(n).replace("invalid", "") for n in ("data.py", "train.py")))


def notebook_findings() -> None:
    cells = json.loads(source("gpt3_zero_shot.ipynb"))["cells"]
    output = "".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
    report("tokenizer and vocabulary in the notebook", f"{'cl100k_base' if 'cl100k_base' in source('data.py') else '?'}, "
           f"{next(x for x in output.splitlines() if x.startswith('Tokenizer vocab size')).split()[-1]}")
    losses = [x.split("loss=")[1].split("]")[0] for x in output.replace("\r", "\n").splitlines() if "100%" in x and "loss=" in x]
    report("stored training loss, epochs 1 to 5", ", ".join(losses))
    report("loss of guessing evenly among 100,277 tokens", f"{math.log(100277):.2f}")


def main() -> None:
    script_findings()
    model_findings()
    sampling_findings()
    data_findings()
    notebook_findings()


if __name__ == "__main__":
    main()
