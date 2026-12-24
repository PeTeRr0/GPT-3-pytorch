# Addition to the rules: memory on the CPU

Written on 24 December 2026 and pushed before the final measurements. [protocol.md](protocol.md) stays as it is. This page adds one value and explains why it is needed.

## What was found

The first run of the memory measurement was stopped after nine measurements, and its values are not used. For a prompt of 512 tokens, the dynamic cache holds 40 MB of tensors, but the process memory of macOS grew by only 2 MB while they were written.

The reason: macOS keeps free blocks for a process and charges them to it, whether they are used or not. The dynamic cache consists of 24 small tensors, and they went into blocks that were already there. `MallocLargeCache=0`, the setting in protocol.md, works only for large blocks. A static cache is one large block and is therefore always seen. So process memory would have made the dynamic cache look smaller than it is.

## What is added

- **Memory in use (CPU):** the memory allocator of macOS counts the blocks that a process really holds, without the free ones. This counter is read after every operation, exactly like PyTorch's counter on the GPU. A tensor of 10 MB raises it by 10.08 MB.
- **The same check on both devices:** when the text is finished, the memory in use may have grown only by the cache. [Tests](../tests/test_benchmarks.py) allow 4 MB more, for buffers of the libraries.
- **Warm-up:** the same prompt and four tokens, already with the counting switched on, because the libraries and the counting itself take some memory once and keep it.

Conclusions about memory rest on this counter for the CPU and on PyTorch's counter for the GPU. Process memory is still measured and reported, as promised.

**The measurement of time does not change.**
