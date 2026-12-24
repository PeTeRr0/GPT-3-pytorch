# How the three methods are checked and measured

Written on 24 December 2026 and pushed before the final measurements of time and memory. Trials were made before, to choose the cells and to test the tools, and an independent review corrected both. The file is not changed afterwards. What turns out differently is reported in the results.

## Questions

1. How much time does a KV cache save, and how does this depend on the length of the text, the batch size and the device?
2. How much memory does it cost, and what is the difference between a cache that grows and one that is reserved beforehand?
3. Do all three methods calculate the same numbers?

## What is compared

One model with the same weights writes the same text in three ways:

| Method | Work for each new token | Memory for keys and values |
|---|---|---|
| **No cache** | The whole sequence is calculated again | None |
| **Dynamic cache** | Only the new token is calculated | Grows with every token. `torch.cat` takes a new block and copies the old content |
| **Static cache** | Only the new token is calculated | Reserved once, for exactly the finished text. New keys and values are written into their place |

**Everything else is equal:** the weights, float32, the attention function (`scaled_dot_product_attention` of PyTorch), the input tokens and the number of new tokens. All methods calculate logits for the last position only. Calculating them for every position would make the method without a cache slower for no reason.

**The dynamic cache is the simple form,** similar to the default cache of Hugging Face Transformers, with one difference: new keys and values are first copied into plain order. They come as views into a larger tensor, and in a trial, `torch.cat` took 2.1 to 2.3 times as long with such views on the Apple GPU, for batches of 2 and 4. A cache that grows in larger steps is not tested.

**The static cache gives the attention only the places that are written.** Other implementations pass the whole reserved length and a mask, which costs more calculation.

## Model and machine

- **Weights:** GPT-2 small, 124 million parameters, pretrained and published by OpenAI. Nothing was trained here. The context is limited to 1,024 tokens.
- **Machine:** Apple M2 with 8 GB of memory and no fan. Two devices: the CPU with 4 threads, and the Apple GPU (MPS). They are never compared with an NVIDIA GPU, which was not available.

## Numbers first

The limits stand in [`numerics.py`](../src/gpt_inference/numerics.py) with their reasons. They are not raised, although some are missed on the real weights.

- **Against Hugging Face,** with the same weights: embeddings, attention, every block, final state, logits and loss.
- **Cache against no cache:** the logits of the whole sequence against those from prompt and single tokens, from pieces of different size, and up to the full context.
- **Against float64:** where float32 misses a limit, this model, its caches and Hugging Face are all compared with Hugging Face's calculation in float64.
- **Close calls:** if the two best tokens are so close that an error within the limit could swap them, another choice is counted but is not an error. Everywhere else it is.
- **Text:** the greedy text of all three methods has to be that of Hugging Face. If a text differs, its first different token is judged by the rule for close calls.

**Already known when this was written** ([parity.json](results/parity.json)): in float32, some stages miss the limit of 1e-5. The largest relative error is 2.6e-5 against Hugging Face, and 3.3e-5 between cache and no cache. In float64 no limit is missed on this text; with another text, one stage came to 1.7e-13 instead of 1e-13. No token was wrong, and all greedy texts were equal. Compared with float64, this model has the same error as Hugging Face, and behind the prompt the caches are not less exact than the calculation of the whole sequence.

## Time

- **Cells, for each device:** batch 1 with prompts of 32, 128, 256, 512 and 960 tokens; batch 2 with 128 and 512; batch 4 with 128, 512 and 960. Always 64 new tokens. The values for 16 and 32 new tokens come from the same runs. 960 + 64 is exactly the context of GPT-2. The number of cells was limited so that one complete run takes one to two hours.
- **The text is fixed beforehand,** from random tokens. The model chooses its token in every step, but the next token of the fixed text follows. So all methods do the same work. The time does not depend on the words.
- **Rounds:** six, each with another order of the three methods. In every round, each method runs in new processes. One process measures all cells of one batch size with one method; then the next method follows. The cells run from small to large in one round and from large to small in the next.
- **Warm-up:** the same prompt and four tokens before every measurement. A trial showed that only the very first call is slow, and that a sequence length that appears for the first time costs nothing extra on the Apple GPU.
- **Clock:** a step ends when the chosen token has arrived in Python. All work of the GPU is then finished.

| Value | From | To |
|---|---|---|
| Setup | Before the cache is reserved | Cache is ready. Almost 0 without a cache and with the dynamic one |
| Prefill | Prompt is given to the model | First new token |
| Time to first token | Setup + prefill | |
| Time per token | One new token | The next one, 63 times per run |
| Total | Setup | Last of 16, 32 or 64 new tokens |
| Tokens per second | Batch x 63 | divided by the time of these 63 steps, without the prefill |

- **Reported:** the median of the six rounds. For the time per token, the median, the middle half and the 95th percentile of all 378 single steps.
- **Without a cache, every step takes longer than the one before,** because the text grows. The median then belongs to about 32 tokens after the prompt, and the middle half and the 95th percentile show this growth and not irregular steps.
- **Ratios:** calculated within each round. Reported are the median, the lowest and the highest of the six.
- **"Faster" is only written** if the ratio is beyond 2% in all six rounds. Otherwise: "no clear difference". With about 190 such comparisons, a few small differences can pass this test by chance, so the ratio always stands next to the word.
- **Noise:** the static cache is measured twice for 1 x 32 and 4 x 128 tokens, here and in the separate question below. The difference between the two shows how exact the values are.
- **Conditions:** mains power, no low-power mode, thermal state "nominal" before every measurement. A measurement is repeated only if the Mac was not on mains power, if the thermal state was "serious" or worse, or, on the CPU, if less than 90% of the CPU time was spent on performance cores. The measured time plays no part. Rejected samples stay in the raw file. After four rejected attempts, without mains power at the start, in low-power mode, or if the conditions cannot be read, the program stops, and the same command continues later.
- **On the GPU, the share of performance cores is written down but rejects nothing.** The CPU only prepares the work there.
- **Heat belongs to the method that makes it.** The method without a cache runs longest and warms this Mac most. If that slows it down, it is part of its time.
- **All prompts are multiples of 32 tokens.** On the Apple GPU the time rises in steps, and one token more than such a multiple took 3% to 20% longer in a trial. Without a cache, the first step after the prefill is therefore clearly slower than the prefill.

## Memory

Every value comes from a process of its own, three times, for batch 1 and 4 with prompts of 128, 512 and 960 tokens and 64 new tokens.

| Name | Meaning |
|---|---|
| **Used cache** | Keys and values of the tokens so far. Calculated: 2 x layers x batch x tokens x heads x head size x bytes per number. Tests compare this with the real tensors |
| **Allocated cache** | The tensors of the cache, used or not |
| **Weights** | All parameters of the model |
| **Highest tensor memory (GPU)** | PyTorch's counter of the Apple GPU, read after every single operation |
| **Process memory (CPU)** | What macOS charges to the process: before the text, and at its highest point |

- **Prefill and decoding are kept apart.** The prompt is calculated in one piece and needs much temporary memory. Only the highest value during the 63 steps after it belongs to the full cache.
- **Temporary memory** is what remains above weights and allocated cache. Memory that a single operation takes and returns inside itself, such as attention scores, is not seen by the counter of the GPU.
- **On the CPU, macOS keeps large freed blocks** and still charges them to the process. In a trial, no cache then seemed to need eight times as much memory as the static cache, and 288 MB of reserved cache seemed to need 4 MB. The memory processes therefore run with `MallocLargeCache=0`. A test checks that this works. The time is measured without it.
- **Process memory on the GPU says little,** because PyTorch reserves 1 GB there at once. It is only in the raw file.
- **None of these values is memory traffic or bandwidth.** How many bytes a step writes or copies is calculated from the shapes, and is always called calculated.

## A separate question: how large should a static cache be?

A static cache for the whole context of 1,024 tokens is compared with one of the exact size, for 1 x 32 and 4 x 128 tokens. The two take turns in six rounds, and their memory is measured in the same way as above.

## What is not done

No quantization, no other attention method, no compiled model, no padding, and no texts of different length in one batch. The results hold for this model on this machine.
