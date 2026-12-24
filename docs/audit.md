# Audit of the original code

This project began in August 2025 as a tutorial about GPT-3, commit [`3a70906`](https://github.com/eunsolch/GPT-3-pytorch/tree/3a70906d3c8a45bd698893c8b1ec7631feb1c4c7). Before anything was changed, its code was read completely and run where possible. The measured values come from [`tools/audit_original.py`](../tools/audit_original.py), which runs the original files from Git history on random weights:

```bash
python tools/audit_original.py
```

## Two defects that matter most

**1. The model was trained without a causal mask.** `train.py` calls `model(input_ids)`. The mask is an optional argument, and without it every token sees all later tokens, also the one it has to predict. Measured on a small model: if only tokens 10 to 15 change, the logits at positions 0 to 9 change by up to 1.126. With the mask they do not change at all. `zero_shot.py` does pass the mask, so the model was used in another way than it was trained.

**2. The top-k filter lets every token through.** The scores outside the top 50 were set to 0 and not to minus infinity:

```python
probs = torch.zeros_like(next_token_logits).scatter_(1, indices, values)
```

After the softmax, 100,227 excluded tokens still have a weight of 1 each. With made-up scores whose highest value is 5, 10 and 15, they get 98.2%, 26.6% and 0.24% of the probability. The right share is 0%.

The old README explains the unusable text with too little data and training. Both defects are at least as likely as a cause. This cannot be decided any more, because the weights were not saved.

## The model

| Part | Verdict | Evidence |
|---|---|---|
| Attention scale and shapes | **Right** | With the mask it agrees with PyTorch's own attention to 1.2e-07 |
| Causal mask function | **Right** | Also for fewer queries than keys. It was only not used in training |
| Order of LayerNorm | **Not GPT-2 or GPT-3** | It stands after each part and its residual connection. Both models normalize before each part and once more at the end |
| Residual connections | **Right** | |
| Token embedding | **Weak** | Multiplied by the square root of 768 and started with a spread of 1, so it reaches 27.7. The learned positions start at 0.02 and hardly count next to it |
| Output layer | **Not tied** | A second matrix with the size of the token embedding |
| GELU | **Other form** | The exact form. GPT-2 was trained with the tanh approximation |
| `DecoderStack` | **Cannot be built** | `Decoder.__init__() missing 1 required positional argument`. It was never used |
| `Attention` | **Never used** | A copy of `MultiHeadAttention` |
| Length | **Not checked** | One token too many ends in `IndexError: index out of range` |

## Tokenizer, data and training

| Part | Verdict | Evidence |
|---|---|---|
| Tokenizer | **Wrong name** | `cl100k_base` with 100,277 tokens belongs to later OpenAI models. GPT-2 and GPT-3 use one with 50,257 |
| Size | **Other than stated** | The README and `configs.py` give a vocabulary of 50,257, which would mean 162,445,824 parameters. With the tokenizer of `data.py` it is 100,277, and the model has 239,276,544 |
| Loss | **Wrong** | `ignore_index=0` was meant for padding, but 0 is the ordinary token `!`. Padding never occurs, because incomplete sequences are dropped |
| Invalid tokens | **Hidden** | They are silently replaced by the first or last token of the vocabulary |
| Separate texts | **Joined** | No separator stands between two sentences |
| Validation | **None** | There is no validation set and no seed |
| Import | **Starts a download** | `data.py` loads the WMT14 dataset outside of every function, so the download starts as soon as the file runs with its imports |
| Scripts | **Cannot run alone** | `configs.py`, `data.py`, `train.py`, `zero_shot.py`, `few_shot.py` and `count_keyword.py` lack their imports. They are parts of a notebook. `one_shot.py` is empty |
| Dependencies | **Unnecessary** | `model.py` imports `functorch`, `datasets`, `spacy`, `tiktoken` and `tqdm` and uses none of them |

## Statements in the old README

- **"The model repeatedly outputs the example"** is a misunderstanding. `generate_text` returns the prompt together with the new text, and the prompt contains the example.
- **"GPT-3 style"** is true only for the general idea. The largest differences are the missing mask in training, the position of LayerNorm, the tokenizer and the size.
- **The word count** looks for parts of words: `non` is also found in `nonsense`, and `être` is in the list twice.

## What was done about it

The model was corrected and not replaced: [`src/gpt_inference/model.py`](../src/gpt_inference/model.py) is the same file with its history. Tests put the missing mask, the late LayerNorm, the scaled embedding, the untied output layer, the exact GELU and the broken top-k filter back, and show that each is noticed. The training scripts were removed, because this project does not train a model.
