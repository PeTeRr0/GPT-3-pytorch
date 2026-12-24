# Third-party notices

## Model weights and tokenizer

**GPT-2 small**, https://huggingface.co/openai-community/gpt2, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`
Pretrained and published by OpenAI in 2019 (Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever). The page states the MIT License; OpenAI's [own repository](https://github.com/openai/gpt-2) uses a [modified MIT License](https://github.com/openai/gpt-2/blob/master/LICENSE), which asks to use the model responsibly and to say clearly which text was created with it. **The weights are not part of this repository.** They are downloaded from that page. The short texts in `docs/results/parity.json` were written by GPT-2.

## Reference

**Transformers**, https://github.com/huggingface/transformers, Apache License 2.0
It is installed only for tests and comparisons. No code was copied from it. The names of the tensors in GPT-2's file, and the settings in its `config.json`, are read in `src/gpt_inference/checkpoint.py`.

## Earlier versions of this repository

**Language Models are Few-Shot Learners**, https://arxiv.org/abs/2005.14165, Tom B. Brown et al.
`assets/figure1.png` to `figure6.png` in the Git history of this repository show figures of this paper. The MIT License of this repository does not cover them. The current files contain none of them.
