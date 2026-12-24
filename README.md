# GPT-style Language Model: Memory-Efficient Autoregressive Inference with KV Cache

[![CI](https://github.com/eunsolch/GPT-3-pytorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eunsolch/GPT-3-pytorch/actions/workflows/ci.yml?query=branch%3Amain)

A decoder-only Transformer in PyTorch loads the public weights of GPT-2 and writes the same text in three ways: without a cache, with a KV cache that grows, and with one that is reserved beforehand. Such a model writes one token, a word or a part of one, at a time. A KV cache keeps what was already calculated for the earlier tokens, so that it is not calculated again. **What does a KV cache save in time, what does it cost in memory, and are the numbers still right?** Measured on an Apple M2 laptop with 8 GB of memory, on its CPU and its GPU.

This is an independent portfolio project for learning and engineering. It is not a product and not maintained continuously. **The weights were pretrained and published by OpenAI. Nothing was trained here.** The architecture is that of GPT-2 and not of GPT-3, although the repository still has its first name.

## Results at a glance

**With a KV cache, each new token comes 2 to 35 times as fast, and the text stays the same.** The longer the text, the larger the gain, and four texts at once gain more than one. The static cache is the fastest in every case. With the dynamic cache, a token takes 4% to 60% longer than with the static one. The price is memory: the cache for four sequences of 1,024 tokens takes 288 MB, which is 61% of the size of the model.

<!-- overview -->
| Device | Batch | Prompt tokens | No cache, per token | Dynamic cache, per token | Static cache, per token | Static cache against no cache | Memory of the static cache |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | 1 | 32 | 29.5 ms | 11.1 ms | 10.6 ms | **2.8 times as fast** | 6.8 MB |
| CPU | 1 | 960 | 267 ms | 14.6 ms | 12.1 ms | **22.0 times as fast** | 72 MB |
| CPU | 4 | 960 | 1,112 ms | 58.5 ms | 36.8 ms | **30.3 times as fast** | 288 MB |
| Apple GPU | 1 | 32 | 13.4 ms | 6.7 ms | 6.4 ms | **2.1 times as fast** | 6.8 MB |
| Apple GPU | 1 | 960 | 102 ms | 8.9 ms | 7.1 ms | **14.2 times as fast** | 72 MB |
| Apple GPU | 4 | 960 | 389 ms | 17.5 ms | 11.1 ms | **35.1 times as fast** | 288 MB |
<!-- end -->

Apple M2 with 8 GB and no fan, macOS 27.3.1, PyTorch 2.16.0, float32, 4 threads on the CPU. "Batch" is the number of texts written at the same time.

- **Short texts gain little:** after a prompt of 32 tokens, a new token comes 2.8 times as fast on the CPU and 2.1 times as fast on the GPU. For four sequences with 960 tokens it is 30 and 35 times. The 30 contain some heat: without a cache, this case warms the CPU ([conditions](docs/results/README.md#conditions)).
- **A complete text usually gains less than a single token,** because every method has to calculate the prompt once. For prompt and 64 new tokens together, the static cache is 2.0 to 23.5 times as fast. The first token comes up to 5% later with a cache.
- **Growing is not free:** the dynamic cache copies itself for every token, and on the CPU the operating system also has to provide new memory for it. For four sequences with about 1,000 tokens these are 279 MB per token (calculated), and each token takes 60% longer than with the static cache.
- **The numbers are right:** no method chose a wrong token, and all compared texts are those of Hugging Face. In float32, some stages miss the limit that was set before ([details](#are-the-numbers-right)).
- **A larger batch is not always better:** on the CPU, two sequences together get fewer new tokens per second than one alone.

The tables are generated from the [raw results](docs/results), and [tests](tests/test_results.py) recompute them and the main numbers in this text.

## The idea

A language model writes one token at a time. For each new token, attention needs a key and a value of every token before it. They never change again, because no token can see a later one. So they can be kept:

```mermaid
flowchart LR
    prompt["Prompt"] --> prefill["Prefill: the whole prompt<br/>in one calculation"]
    prefill -- "keys and values<br/>of the prompt" --> cache[("KV cache<br/>2 tensors per layer")]
    prefill --> token["Next token"]
    token --> step["Decode: only<br/>the new token"]
    cache -- "all keys and values<br/>so far" --> step
    step -- "one new key and value<br/>per layer" --> cache
    step --> token
    token ~~~ space[" "]
    style space fill:none,stroke:none
```

| Method | Calculated for each new token | What happens in memory |
|---|---|---|
| **No cache** | All tokens so far | Nothing is kept |
| **Dynamic cache** | One token | Grows with the text. `torch.cat` takes a new block and copies all old keys and values into it |
| **Static cache** | One token | The full size is reserved once. The new key and value are written into their place |

All three use the same weights, the same attention function and the same tokens, and calculate logits for the last position only. The model has 12 blocks with 12 attention heads, LayerNorm before each part, learned positions, and an output layer that shares its weights with the token embedding: [model.py](src/gpt_inference/model.py), [cache.py](src/gpt_inference/cache.py), [generate.py](src/gpt_inference/generate.py).

## How much memory a cache needs

> 2 (keys and values) x layers x batch x tokens x key/value heads x head size x bytes per number

For GPT-2 small in float32 these are 2 x 12 x 12 x 64 x 4 = 73,728 bytes for every token of every sequence. GPT-2 has one key/value head for each of its 12 heads; many newer models share them. The size grows evenly with the length and with the batch. In all tables, 1 MB is 1,048,576 bytes and 1 KB is 1,024 bytes.

<!-- cache_size -->
| Batch | 128 tokens | 512 tokens | 1,024 tokens | 1,024 tokens, compared with the weights |
| --- | --- | --- | --- | --- |
| 1 | 9.0 MB | 36 MB | 72 MB | 15% |
| 2 | 18 MB | 72 MB | 144 MB | 30% |
| 4 | 36 MB | 144 MB | 288 MB | 61% |
<!-- end -->

[Tests](tests/test_cache.py) compare the formula with the real tensors, byte by byte.

## Are the numbers right?

<!-- parity -->
| Device and number type | Limit, set before | Largest error against Hugging Face, any stage | Logits against Hugging Face | Logits, cache against no cache | Wrong tokens | Greedy texts equal to Hugging Face |
| --- | --- | --- | --- | --- | --- | --- |
| CPU, float64 | 1e-13 | 2.8e-14 (final state) | 2.8e-14 | 5.2e-14 | 0 of 6,448 | 6 of 6 |
| CPU, float32 | 1e-05 | 2.1e-05 (final state) | 1.3e-05 | 2.8e-05 | 0 of 6,448 | 6 of 6 |
| Apple GPU, float32 | 1e-05 | 2.6e-05 (final state) | 1.5e-05 | 3.3e-05 | 0 of 6,448 | 6 of 6 |
<!-- end -->

- **No wrong token.** The three methods and Hugging Face choose the same token at every compared position. Of the 6,448 positions, 1,962 use keys and values from a cache. A different choice would have been excused between two almost equal tokens, but even there no choice differed.
- **In float32, the limit was missed, and it was not raised.** As a yardstick, everything was also compared with Hugging Face's calculation in float64. This model and Hugging Face then have practically the same error: 3.4e-5 and 3.2e-5 on the CPU, and 3.0e-5 for both on the GPU.
- **A cache does not make the numbers worse.** For the tokens after the prompt, the logits with a cache are even closer to float64 than those of the whole sequence: 2.6e-6 against 2.8e-5 on the CPU. The reason was not examined.
- **Unwritten places cannot take part.** Tests fill the empty part of the static cache with NaN, so any use of it would show in the result.

## Time

![Time for one new token over the length of the prompt, for CPU and GPU and for batch 1 and 4. Without a cache the time grows steeply. With both caches it stays almost flat, a little less so with the dynamic one.](docs/results/time.png)

**Without a cache, every token costs as much as the whole text before it.** On the CPU, one token takes 30 ms after a prompt of 32 tokens and 267 ms after 960. With the static cache it is 10.6 ms and 12.1 ms.

**The dynamic cache pays for growing.** The more it holds, the more it has to copy for one new token:

<!-- copies -->
| Batch x prompt | Copied per token by the dynamic cache (calculated) | Written per token by the static cache (calculated) | Dynamic minus static, CPU (measured) | Dynamic minus static, Apple GPU (measured) |
| --- | --- | --- | --- | --- |
| 1 x 32 | 4.5 MB | 72 KB | +0.48 ms | +0.32 ms |
| 1 x 960 | 70 MB | 72 KB | +2.47 ms | +1.80 ms |
| 4 x 128 | 45 MB | 288 KB | +1.88 ms | +1.05 ms |
| 4 x 512 | 153 MB | 288 KB | +4.81 ms | +3.58 ms |
| 4 x 960 | 279 MB | 288 KB | +21.64 ms | +6.38 ms |
<!-- end -->

**In the largest case on the CPU, new memory costs as much as copying.** Three of four steps take 59 ms and every fourth one 47 ms. The static cache needs 37 ms. The reason is the size of a memory page: one more token makes each tensor three quarters of a page longer. In every fourth step, the new tensor needs as many pages as the one that was just freed, and macOS gives the same block back. In the others it has to provide about 17,000 new pages for one token ([measured](docs/results/README.md#why-the-dynamic-cache-has-slow-and-fast-steps-on-the-cpu)). The static cache takes its pages once, when it is reserved, and causes no page faults after that.

The measured times are medians of 378 single steps. All ratios with their lowest and highest round, the 95th percentiles, and the times for 16, 32 and 64 new tokens: [docs/results](docs/results/README.md).

![New tokens per second after a prompt of 512 tokens, for batch 1, 2 and 4.](docs/results/throughput.png)

- **Without a cache, a larger batch brings almost nothing for long prompts.** The device is already busy with repeating old work: after 512 tokens, 18 to 20 tokens per second on the GPU, for one sequence and for four.
- **With the static cache, four sequences on the GPU get 2.9 times as many tokens per second as one.**
- **On the CPU, a batch of 2 is a step back:** 62 tokens per second instead of 88. All matrix products of one step take 9 ms with one row and 28 ms with two, and then it hardly changes up to eight rows ([table](docs/results/README.md#why-a-batch-of-2-is-slow-on-the-cpu)). So two sequences pay almost the same as four.

## Memory

![Highest memory in use with batch 4 on the CPU and the Apple GPU, divided into cache and temporary memory, while the prompt is calculated and during the 63 tokens after it.](docs/results/memory.png)

- **The cache is as large as calculated.** When the text was finished, the memory in use had grown by the cache and little else: on the CPU at most 0.4 MB, and on the GPU at most 2 MB, with one exception of 7.9 MB ([details](docs/results/README.md#what-turned-out-differently)).
- **With a cache, the highest point is usually the prompt.** Its calculation needs up to 125 MB of temporary memory, with every method. The static cache is already complete at that time, and the dynamic one still lacks the 64 new places. Only the dynamic cache with a prompt of 128 tokens needs more later. Without a cache, the last token needs the most.
- **After the prompt it is the other way round.** The dynamic cache needs up to 25 MB more than its size, because the old and the new tensor of a layer exist side by side while one is copied into the other. The static cache needs at most 3 MB more.
- **No cache needs the least memory:** at most 135 MB in the largest case, against 412 MB with the static cache and 394 MB with the dynamic one. This is the trade: about three times the memory above the weights for 30 times the speed on the CPU.

The memory in use is read after every single operation, on the GPU from PyTorch and on the CPU from the memory allocator of macOS. What one operation takes and returns inside itself, such as the attention scores, is not seen. Memory traffic and bandwidth were not measured.

## What a KV cache avoids, and what it does not

- **Avoided:** everything for the earlier tokens in all 12 blocks: queries, keys, values, their attention, LayerNorm and MLP. That attention alone grows with the square of the length. Without a cache, all of this is calculated again for every new token, with the same result each time.
- **Not avoided:** the new token still has to look at every earlier one. Its query is multiplied with every key, and every value is added up. From 32 to 960 tokens, one token with the static cache therefore takes 14% longer on the CPU and 11% longer on the GPU.
- **Also not avoided:** every new token passes through all weights of the model. Even in the smallest case this takes 10.6 ms on the CPU and 6.4 ms on the GPU. That is why a cache gains little for short texts.
- **The static cache is better if the final length is known.** It never copies and never asks for new memory. But its places count from the first token on, whether they are used or not.
- **The dynamic cache can be better if the length is unknown and memory is short.** It never holds more than it needs, apart from the moment of copying. On the GPU, however, PyTorch reserved 2 GB instead of 1 GB for it in the largest case.

**What this means for AI hardware:** a KV cache turns repeated calculation into memory. The formula grows with layers, width, length and batch at the same time, so for larger models, longer texts and many users, memory decides how many sequences fit on a device. Each step then needs little calculation, but it has to read all weights, once for the whole batch, and the used cache of every sequence. This last point follows from the calculation; the traffic itself was not measured here.

## How large should a static cache be?

<!-- capacity -->
| Device | Batch x prompt | Allocated: exact size / 1,024 places | Used of 1,024 places | Setup | Time per token | Time ratio |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 6.8 MB / 72 MB | 9% | 0.4 / 1.3 ms | 10.62 / 10.63 ms | 1.001, no clear difference |
| CPU | 4 x 128 | 54 MB / 288 MB | 19% | 2.1 / 4.9 ms | 31.15 / 30.91 ms | 0.994, no clear difference |
| Apple GPU | 1 x 32 | 6.8 MB / 72 MB | 9% | 0.3 / 1.0 ms | 6.42 / 6.42 ms | 1.001, no clear difference |
| Apple GPU | 4 x 128 | 54 MB / 288 MB | 19% | 0.8 / 3.3 ms | 8.28 / 8.25 ms | 0.996, no clear difference |
<!-- end -->

**Reserving too much costs memory, but no time per token.** With 1,024 places for a text of 96 tokens, 91% of the cache stays empty. The time per token does not change, because attention receives only the places that are written. Implementations that pass the whole length with a mask, such as the `StaticCache` of Hugging Face, would behave differently and were not measured.

## Try it

Python 3.11 or later, on Linux or on a Mac with Apple Silicon.

```bash
git clone https://github.com/eunsolch/GPT-3-pytorch.git
cd GPT-3-pytorch
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[checkpoint]"
```

**Without a download:** a tiny model with random weights. Its text means nothing, but all three methods write the same.

```python
import torch
from gpt_inference.cache import StaticCache
from gpt_inference.config import GPTConfig
from gpt_inference.generate import generate
from gpt_inference.model import GPT

torch.manual_seed(0)
config = GPTConfig(vocab_size=100, context=64, width=32, depth=2, heads=4, mlp_width=128)
model, prompt = GPT(config).eval(), torch.tensor([[1, 2, 3, 4]])

texts = [generate(model, prompt, 20, method=m) for m in ("none", "dynamic", "static")]
print(all(torch.equal(t, texts[0]) for t in texts))
print(StaticCache(config, batch=1, capacity=64).allocated_bytes, "bytes")
# True
# 32768 bytes
```

**With GPT-2:** the first run downloads 550 MB from Hugging Face and checks the files.

```python
from gpt_inference import hub
from gpt_inference.checkpoint import load_gpt2
from gpt_inference.generate import generate
from gpt_inference.text import Text

folder = hub.fetch()
model, text = load_gpt2(folder), Text(folder / "tokenizer.json")
tokens = generate(model, text.encode("The memory of a computer is"), 12)
print(text.decode(tokens[0]))
# The memory of a computer is a memory that is stored in a computer. The memory of
```

GPT-2 is a small model from 2019. It writes fluent sentences, and many of them are wrong.

## Reproduce

```bash
pip install -c constraints.txt -e ".[checkpoint,reference,report,test]"    # the versions used here, Python 3.12 or later
pytest                                               # no download, no GPU
python tools/audit_original.py                       # what was wrong in the original code

python -m gpt_inference.hub                          # downloads the checkpoint
pytest tests/external                                # tests with the real weights, about 3 GB of memory
```

On a Mac with Apple Silicon:

```bash
OUT=artifacts/my-mac                                 # ignored by Git, the published results stay untouched
python -m tools.verify_checkpoint --out $OUT/parity.json    # about 5 minutes
python -m benchmarks.memory --out $OUT               # about 20 minutes
python -m benchmarks.latency --out $OUT              # about an hour on an Apple M2: mains power, other programs closed
python -m benchmarks.explain --out $OUT              # less than a minute
python -m benchmarks.report --results $OUT
```

The latency run can be interrupted and continues with the same command. The rules were [written down](docs/protocol.md) and pushed before the final measurements. All results: [docs/results](docs/results/README.md).

## Structure

```
src/gpt_inference/   model, caches, generation, weight conversion, pinned download
benchmarks/          time and memory, and the report made from all raw results
tests/               small random models, no download; tests/external uses the real weights
tools/               comparison with Hugging Face, audit of the original code
docs/                audit, history, rules, results
```

[CI](.github/workflows/ci.yml) runs the tests on Linux and on Apple Silicon. One more job follows the [installation](#try-it) with the newest version of every package and runs the first example. CI downloads no weights and never checks speed. The tests on the Apple GPU run only on a real Mac, because PyTorch itself calculates wrongly on the virtual GPU of CI.

## Limits

- **One small model on one laptop.** All results hold for GPT-2 small in float32 on an Apple M2. Larger models and other hardware can give other ratios. The code accepts CUDA, but this was never tested.
- **At most 1,024 tokens.** GPT-2 has no positions beyond that. Nothing is dropped to go further; the program stops with an error.
- **The dynamic cache is the simple form.** One that grows in larger steps would copy less often. This was not tested. The one here first copies the new keys and values into plain order, which the default cache of Hugging Face does not do ([reason](docs/protocol.md#what-is-compared)).
- **All sequences of a batch have the same length.** Padding is not supported. With different lengths, a static cache would waste more.
- **Time was measured with fixed random tokens,** so that all methods do the same work. Real text was checked separately and not timed.
- **Every step ends in Python,** as in simple programs. A server that prepares several steps ahead, or a compiled model, would have other fixed costs.
- **The quality of the text was not examined.** GPT-2 is from 2019 and often repeats itself.

## Where this started

The first version was a tutorial about GPT-3 with a model of its own. **It was trained without a causal mask,** so every token could see the one it had to predict, and its top-k filter let excluded tokens through. Its text was unusable. The old training loss is [kept as a historical, unverified number](docs/history.md#the-old-training-result). The [audit](docs/audit.md) lists everything that was found, and tests put the main defects back to show that they would be noticed now. The new version was built with AI assistance.

## References

1. Alec Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), 2019. The model and the weights: [openai/gpt-2](https://github.com/openai/gpt-2), [checkpoint](https://huggingface.co/openai-community/gpt2).
2. Ashish Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
3. Reiner Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102), 2022. Prefill, decoding and the memory of the KV cache.
4. Tom B. Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), 2020. GPT-3, the subject of the first version.

## License

MIT ([LICENSE](LICENSE)). The weights, the tokenizer and the reference library have their own notices: [THIRD_PARTY.md](THIRD_PARTY.md).
