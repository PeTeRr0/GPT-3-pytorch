"""The public checkpoint, pinned by revision and SHA-256. Nothing is downloaded on import. Files go to Hugging Face's cache (HF_HOME).

    python -m gpt_inference.hub      # downloads 550 MB once, checks the files, and prints their folder
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    files: dict[str, str]  # {file: SHA-256}


# GPT-2 small by OpenAI (2019), MIT License. Pretrained by OpenAI and not here. Its model card: https://github.com/openai/gpt-2/blob/master/model_card.md
GPT2 = Source(
    "openai-community/gpt2",
    "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    {
        "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
        "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    },
)


def _download(source: Source, name: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError('the download needs the "checkpoint" extra: pip install -e ".[checkpoint]"') from exc
    return hf_hub_download(source.repo, name, revision=source.revision)


def fetch(source: Source = GPT2) -> Path:
    """Download what is not there yet, check every file, and return the folder."""
    for name, expected in source.files.items():
        path = Path(_download(source, name))
        with path.open("rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != expected:
            raise ValueError(f"{name} of {source.repo} has changed: SHA-256 is {found}, expected {expected}")
    return path.parent


if __name__ == "__main__":
    print(fetch())
