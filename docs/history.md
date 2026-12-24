# Where the code came from, and the old result

## Origin of the original files

| File in commit [`3a70906`](https://github.com/eunsolch/GPT-3-pytorch/tree/3a70906d3c8a45bd698893c8b1ec7631feb1c4c7) | Source | Today |
|---|---|---|
| `model.py` | Own work, further developed from the author's [attention-is-all-you-need-pytorch](https://github.com/eunsolch/attention-is-all-you-need-pytorch) | Corrected, now `src/gpt_inference/model.py` |
| `configs.py`, `data.py`, `train.py`, `zero_shot.py`, `few_shot.py`, `count_keyword.py` | Cells of the notebook | Removed |
| `one_shot.py` | Empty | Removed |
| `gpt3_zero_shot.ipynb` | Own work, with the stored output of the training | Removed. The numbers are below |
| `assets/figure1.png` to `figure6.png` | Figures of the [GPT-3 paper](https://arxiv.org/abs/2005.14165) by Brown et al. | Removed. arXiv has only the right to distribute the paper, so the MIT License of this repository cannot cover them |

A search of public code on GitHub found the characteristic lines of the code only in the author's own repositories. The removed files remain in the Git history.

## The branch `master`

It contains three later notebooks from December 2025. They use the mask in training, and their top-k filter is right. LayerNorm still stands after each part, and the output layer is not tied, although the text says so. **They contain no result:** the stored output ends with a CUDA error before the first training step. The branch is unchanged.

## The old training result

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Training loss | 4.62 | 3.6 | 3.2 | 2.98 | 2.83 |

These numbers are the stored output of the notebook: 1.3 million sentences from WMT14, on an A100 in Google Colab.

**They are historical and were not verified.** They were not repeated, because this project trains no model. The loss is also not that of a language model: without a mask, the model could see the token it had to predict ([audit.md](audit.md)). There was no validation set, no seed, and the weights were not saved.

The three translation tests, without, with one and with three examples in the prompt, produced unusable text. They are not a statement about few-shot learning, neither for this model nor for GPT-3.
