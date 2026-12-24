"""docs/audit.md describes the original code. These findings are measured again on the files from Git history."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "3a70906d3c8a45bd698893c8b1ec7631feb1c4c7"

FINDINGS = {  # line of the tool: how its value starts
    "data.py alone": "fails: NameError",
    "train.py alone": "fails: NameError",
    "size of one_shot.py": "0 bytes",
    "imported by model.py and not used in it": "functorch, datasets, spacy, tiktoken, tqdm",
    "the call in train.py": "logits = model(input_ids)",
    "tokens 10-15 change logits 0-9, as in training, without a mask": "1.1",
    "tokens 10-15 change logits 0-9, with the mask of zero_shot.py": "0.000",
    "LayerNorm after each part (GPT-2 and GPT-3: before)": "True",
    "DecoderStack, constructor": "fails: TypeError",
    "33 tokens in a model for 32": "fails: IndexError",
    "parameters of the trained configuration": "239,276,544",
    "output layer shares the token embedding": "False",
    "spread at the start: tokens, positions": "27.7, 0.02",
    "probability outside the top 50, highest score 5": "98.2%",
    "probability outside the top 50, highest score 10": "26.6%",
    "probability outside the top 50, highest score 15": "0.244%",
    "the invalid tokens 999 and -5 of a vocabulary of 100 become": "99, 0",
    "two texts in one sequence, separator between them": "none",
    "the loss": "criterion = nn.CrossEntropyLoss(ignore_index=0)",
    "a seed in data.py or train.py": "False",
    "a validation set in data.py or train.py": "False",
    "stored training loss, epochs 1 to 5": "4.62, 3.6, 3.2, 2.98, 2.83",
}


def test_the_audit_still_finds_every_defect():
    if subprocess.run(["git", "cat-file", "-e", COMMIT], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("the first version is not in this copy; a full clone is needed")
    printed = subprocess.run([sys.executable, "tools/audit_original.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    for topic, expected in FINDINGS.items():
        line, = (x for x in printed if x.startswith(topic + " "))
        assert line.removeprefix(topic).strip().startswith(expected), line
