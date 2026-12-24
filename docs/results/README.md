# All results

Every table on this page is generated from the raw files in this folder by `python -m benchmarks.report`. The rules are in [protocol.md](../protocol.md) and [protocol_addition.md](../protocol_addition.md), both pushed before the final measurements. "4 x 960" means four sequences with a prompt of 960 tokens each. Machine: Apple M2, 8 GB of memory, no fan, macOS 27.3.1, PyTorch 2.16.0, float32, 4 threads on the CPU.

## Numbers

<!-- yardstick -->
| Relative error against float64, 1,024 tokens | This model, worst stage | Hugging Face, worst stage | This model, logits | Hugging Face, logits | Logits with the dynamic cache | Logits with the static cache |
| --- | --- | --- | --- | --- | --- | --- |
| CPU, float32 | 3.4e-05 | 3.2e-05 | 3.0e-05 | 3.0e-05 | 2.6e-06 | 2.6e-06 |
| Apple GPU, float32 | 3.0e-05 | 3.0e-05 | 3.0e-05 | 3.0e-05 | 3.0e-06 | 3.0e-06 |
<!-- end -->

The first four columns cover all 1,024 tokens. The last two cover only the 64 tokens after a prompt of 960, because all methods calculate the prompt in the same way. For these 64 tokens, the whole sequence without a cache has an error of 2.8e-5 on both devices.

<!-- missed -->
| Device and number type | Comparison | Largest relative error | Limit | Limit missed by |
| --- | --- | --- | --- | --- |
| CPU, float64 | 1 x 1,024 tokens, against Hugging Face | 2.8e-14 | 1e-13 | none |
| CPU, float64 | 2 x 256 tokens, against Hugging Face | 2.8e-14 | 1e-13 | none |
| CPU, float64 | 1 x 1,024, prompt 960, then single tokens, cache against no cache | 5.2e-14 | 1e-13 | none |
| CPU, float64 | 4 x 192, prompt 128, then single tokens, cache against no cache | 2.4e-14 | 1e-13 | none |
| CPU, float64 | 2 x 300, pieces of different size, cache against no cache | 2.5e-14 | 1e-13 | none |
| CPU, float64 | 1 x 64, only single tokens, cache against no cache | 4.2e-14 | 1e-13 | none |
| CPU, float32 | 1 x 1,024 tokens, against Hugging Face | 2.1e-05 | 1e-05 | attention 2, attention 3, block 11, final state, logits |
| CPU, float32 | 2 x 256 tokens, against Hugging Face | 1.3e-05 | 1e-05 | logits |
| CPU, float32 | 1 x 1,024, prompt 960, then single tokens, cache against no cache | 2.8e-05 | 1e-05 | logits |
| CPU, float32 | 4 x 192, prompt 128, then single tokens, cache against no cache | 1.2e-05 | 1e-05 | logits |
| CPU, float32 | 2 x 300, pieces of different size, cache against no cache | 1.3e-05 | 1e-05 | logits |
| CPU, float32 | 1 x 64, only single tokens, cache against no cache | 2.3e-05 | 1e-05 | logits |
| Apple GPU, float32 | 1 x 1,024 tokens, against Hugging Face | 2.6e-05 | 1e-05 | attention 10, attention 2, attention 3, final state, logits |
| Apple GPU, float32 | 2 x 256 tokens, against Hugging Face | 1.5e-05 | 1e-05 | logits |
| Apple GPU, float32 | 1 x 1,024, prompt 960, then single tokens, cache against no cache | 2.8e-05 | 1e-05 | logits |
| Apple GPU, float32 | 4 x 192, prompt 128, then single tokens, cache against no cache | 3.3e-05 | 1e-05 | logits |
| Apple GPU, float32 | 2 x 300, pieces of different size, cache against no cache | 2.8e-05 | 1e-05 | logits |
| Apple GPU, float32 | 1 x 64, only single tokens, cache against no cache | 2.3e-05 | 1e-05 | logits |
<!-- end -->

The limits and their reasons: [numerics.py](../../src/gpt_inference/numerics.py). They were not raised. Row 0 of each batch is [ordinary text](../../tools/text.txt), and the others are random tokens.

### Greedy text

<!-- texts -->
| Prompt | Beginning of the text that GPT-2 writes, the same with all methods |
| --- | --- |
| The memory of a computer is | a memory that is stored in a computer. The memory of a computer is a memory that is stored in a computer.  The memory of a computer is a memory that is stored in a compu ... |
| A wafer is a thin slice of | paper that is cut into small pieces and then placed on a baking sheet. The wafer is then placed on a baking sheet and the paper is baked for about 30 minutes. The wafer ... |
| In the year 2050, people will | be able to buy a home in the United States, and the average home price will be $1,000,000.  The average home price in the United States is $1,000,000.  The average home ... |
| The most important thing about writing software is | that it's easy to understand. It's easy to understand what you're doing. It's easy to understand what you're doing. It's easy to understand what you're doing. It's easy ... |
| Once upon a time, there was a small | group of people who were trying to get out of the house. They were trying to get out of the house. They were trying to get out of the house. They were trying to get out ... |
| The difference between a cache and main memory is that | the cache is used to store the data that is stored in the main memory. The main memory is used to store the data that is stored in the main memory.  The main memory is u ... |
<!-- end -->

These texts were written by GPT-2. Many of their statements are wrong, and most of them repeat themselves.

## Time

### One new token

<!-- tokens -->
| Device | Batch x prompt | No cache, ms: median (middle half), 95th percentile | Dynamic cache, ms: median (middle half), 95th percentile | Static cache, ms: median (middle half), 95th percentile |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 29.53 (28.54 to 33.07), 34.05 | 11.10 (11.02 to 11.17), 11.27 | 10.62 (10.59 to 10.65), 10.72 |
| CPU | 1 x 128 | 45.79 (43.67 to 50.33), 52.00 | 11.57 (11.49 to 11.66), 11.74 | 10.78 (10.75 to 10.80), 11.04 |
| CPU | 1 x 256 | 74.62 (71.26 to 79.34), 83.09 | 12.18 (12.12 to 12.25), 12.34 | 11.05 (11.03 to 11.08), 11.14 |
| CPU | 1 x 512 | 144.76 (141.12 to 150.50), 152.37 | 13.04 (13.00 to 13.09), 13.19 | 11.36 (11.34 to 11.39), 11.46 |
| CPU | 1 x 960 | 267.09 (261.72 to 274.74), 290.27 | 14.61 (14.53 to 15.73), 18.15 | 12.14 (12.11 to 12.18), 12.26 |
| CPU | 2 x 128 | 83.40 (75.99 to 89.51), 96.17 | 31.99 (31.88 to 32.12), 32.30 | 30.79 (30.73 to 30.87), 30.98 |
| CPU | 2 x 512 | 280.14 (273.82 to 289.64), 301.59 | 36.31 (35.11 to 38.07), 39.31 | 32.12 (32.06 to 32.19), 32.35 |
| CPU | 4 x 128 | 152.76 (138.83 to 168.80), 186.80 | 33.09 (32.51 to 33.78), 36.33 | 31.21 (30.79 to 31.43), 31.68 |
| CPU | 4 x 512 | 577.58 (537.96 to 604.51), 623.82 | 38.69 (38.49 to 39.30), 40.63 | 33.88 (33.45 to 34.09), 34.26 |
| CPU | 4 x 960 | 1112.05 (1085.74 to 1136.75), 1157.33 | 58.45 (48.20 to 59.67), 61.79 | 36.81 (36.45 to 37.07), 37.25 |
| Apple GPU | 1 x 32 | 13.35 (11.45 to 14.11), 15.09 | 6.73 (6.69 to 6.78), 6.84 | 6.42 (6.39 to 6.44), 6.49 |
| Apple GPU | 1 x 128 | 19.65 (18.89 to 21.97), 22.56 | 6.97 (6.93 to 7.02), 7.07 | 6.50 (6.47 to 6.52), 6.55 |
| Apple GPU | 1 x 256 | 32.62 (31.32 to 33.61), 34.97 | 7.26 (7.22 to 7.32), 7.37 | 6.58 (6.56 to 6.61), 6.66 |
| Apple GPU | 1 x 512 | 54.83 (54.13 to 56.70), 56.95 | 7.86 (7.82 to 7.90), 7.96 | 6.81 (6.79 to 6.83), 6.86 |
| Apple GPU | 1 x 960 | 101.67 (100.45 to 102.88), 103.62 | 8.94 (8.89 to 8.99), 9.03 | 7.15 (7.12 to 7.17), 7.21 |
| Apple GPU | 2 x 128 | 33.38 (31.56 to 36.48), 37.57 | 8.17 (8.07 to 8.30), 8.43 | 7.61 (7.57 to 7.66), 7.77 |
| Apple GPU | 2 x 512 | 104.53 (102.49 to 107.56), 109.21 | 10.05 (9.97 to 10.13), 10.21 | 8.33 (8.27 to 8.38), 8.64 |
| Apple GPU | 4 x 128 | 59.32 (54.68 to 66.26), 70.30 | 9.34 (9.22 to 9.46), 9.60 | 8.29 (8.20 to 8.34), 8.42 |
| Apple GPU | 4 x 512 | 202.54 (197.48 to 210.50), 215.32 | 13.16 (12.89 to 13.34), 13.47 | 9.58 (9.49 to 9.62), 9.73 |
| Apple GPU | 4 x 960 | 389.20 (384.17 to 398.42), 402.80 | 17.47 (17.11 to 17.65), 17.81 | 11.08 (10.96 to 11.13), 11.24 |
<!-- end -->

378 single steps for each value. Without a cache, the steps become longer as the text grows, and for 4 x 960 on the CPU also because the computer becomes warm. There, the middle half and the 95th percentile show this growth and not irregular steps.

<!-- ratios -->
| Device | Batch x prompt | Dynamic cache against no cache | Static cache against no cache | Static cache against dynamic cache |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 2.66 (2.63 to 2.75), faster | 2.78 (2.75 to 2.91), faster | 1.05 (1.04 to 1.06), faster |
| CPU | 1 x 128 | 3.92 (3.91 to 3.98), faster | 4.22 (4.20 to 4.26), faster | 1.07 (1.07 to 1.08), faster |
| CPU | 1 x 256 | 6.12 (5.93 to 6.18), faster | 6.76 (6.53 to 6.82), faster | 1.10 (1.10 to 1.11), faster |
| CPU | 1 x 512 | 11.09 (10.82 to 11.36), faster | 12.75 (12.43 to 13.00), faster | 1.15 (1.15 to 1.15), faster |
| CPU | 1 x 960 | 18.20 (18.14 to 18.42), faster | 21.96 (21.79 to 22.13), faster | 1.20 (1.20 to 1.21), faster |
| CPU | 2 x 128 | 2.60 (2.58 to 2.61), faster | 2.71 (2.69 to 2.71), faster | 1.04 (1.04 to 1.04), faster |
| CPU | 2 x 512 | 7.67 (7.65 to 7.72), faster | 8.69 (8.66 to 8.75), faster | 1.13 (1.12 to 1.14), faster |
| CPU | 4 x 128 | 4.65 (4.44 to 4.83), faster | 4.89 (4.71 to 5.10), faster | 1.06 (1.05 to 1.06), faster |
| CPU | 4 x 512 | 14.54 (14.03 to 15.06), faster | 16.78 (15.90 to 17.75), faster | 1.15 (1.13 to 1.18), faster |
| CPU | 4 x 960 | 19.06 (18.31 to 19.26), faster | 30.28 (29.89 to 30.63), faster | 1.60 (1.58 to 1.63), faster |
| Apple GPU | 1 x 32 | 1.99 (1.83 to 2.00), faster | 2.09 (1.92 to 2.10), faster | 1.05 (1.05 to 1.05), faster |
| Apple GPU | 1 x 128 | 2.78 (2.76 to 2.98), faster | 2.99 (2.97 to 3.20), faster | 1.07 (1.07 to 1.07), faster |
| Apple GPU | 1 x 256 | 4.47 (4.32 to 4.62), faster | 4.93 (4.77 to 5.08), faster | 1.10 (1.10 to 1.11), faster |
| Apple GPU | 1 x 512 | 6.97 (6.96 to 6.98), faster | 8.05 (8.03 to 8.06), faster | 1.15 (1.15 to 1.16), faster |
| Apple GPU | 1 x 960 | 11.37 (11.24 to 11.46), faster | 14.20 (14.09 to 14.34), faster | 1.25 (1.24 to 1.25), faster |
| Apple GPU | 2 x 128 | 4.06 (3.98 to 4.13), faster | 4.37 (4.30 to 4.41), faster | 1.07 (1.06 to 1.09), faster |
| Apple GPU | 2 x 512 | 10.33 (10.31 to 10.37), faster | 12.49 (12.45 to 12.53), faster | 1.21 (1.20 to 1.21), faster |
| Apple GPU | 4 x 128 | 6.35 (6.32 to 6.37), faster | 7.15 (7.11 to 7.22), faster | 1.13 (1.12 to 1.13), faster |
| Apple GPU | 4 x 512 | 15.39 (15.35 to 15.45), faster | 21.16 (21.06 to 21.25), faster | 1.38 (1.37 to 1.38), faster |
| Apple GPU | 4 x 960 | 22.25 (22.14 to 22.45), faster | 35.10 (34.97 to 35.23), faster | 1.58 (1.57 to 1.58), faster |
<!-- end -->

Ratio of the median times per token, calculated within each round: median (lowest to highest of six rounds). "Faster" is written only if the ratio is beyond 2% in all six rounds.

### First token

<!-- first_token -->
| Device | Batch x prompt | No cache, ms: setup + prefill | Dynamic cache, ms: setup + prefill | Static cache, ms: setup + prefill |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 0.0 + 22.9 | 0.0 + 23.4 | 0.4 + 23.6 |
| CPU | 1 x 128 | 0.0 + 38.9 | 0.0 + 40.2 | 0.8 + 40.1 |
| CPU | 1 x 256 | 0.0 + 65.5 | 0.0 + 67.6 | 1.0 + 68.0 |
| CPU | 1 x 512 | 0.0 + 130.9 | 0.0 + 135.8 | 1.3 + 131.2 |
| CPU | 1 x 960 | 0.0 + 251.5 | 0.0 + 252.9 | 2.7 + 255.9 |
| CPU | 2 x 128 | 0.0 + 65.5 | 0.0 + 67.6 | 1.1 + 67.4 |
| CPU | 2 x 512 | 0.0 + 256.3 | 0.0 + 264.5 | 3.1 + 264.5 |
| CPU | 4 x 128 | 0.0 + 123.9 | 0.0 + 119.7 | 2.1 + 120.2 |
| CPU | 4 x 512 | 0.0 + 507.3 | 0.0 + 511.0 | 4.2 + 511.2 |
| CPU | 4 x 960 | 0.0 + 946.6 | 0.0 + 927.5 | 8.1 + 931.8 |
| Apple GPU | 1 x 32 | 0.0 + 9.4 | 0.0 + 9.3 | 0.3 + 9.4 |
| Apple GPU | 1 x 128 | 0.0 + 16.0 | 0.0 + 16.2 | 0.4 + 16.4 |
| Apple GPU | 1 x 256 | 0.0 + 25.5 | 0.0 + 25.9 | 0.5 + 25.9 |
| Apple GPU | 1 x 512 | 0.0 + 49.6 | 0.0 + 50.5 | 0.7 + 50.8 |
| Apple GPU | 1 x 960 | 0.0 + 92.5 | 0.0 + 94.1 | 1.0 + 94.3 |
| Apple GPU | 2 x 128 | 0.0 + 24.9 | 0.0 + 25.5 | 0.5 + 25.6 |
| Apple GPU | 2 x 512 | 0.0 + 91.7 | 0.0 + 93.6 | 1.1 + 93.5 |
| Apple GPU | 4 x 128 | 0.0 + 47.3 | 0.0 + 48.2 | 0.8 + 48.3 |
| Apple GPU | 4 x 512 | 0.0 + 178.7 | 0.0 + 182.4 | 2.0 + 182.0 |
| Apple GPU | 4 x 960 | 0.0 + 355.3 | 0.0 + 361.9 | 3.3 + 362.0 |
<!-- end -->

Setup is the time to reserve the cache, and prefill is the calculation of the prompt. A cache does not help here, and it usually costs a little, because the keys and values have to be stored. With the static cache, the first token is 3% to 5% slower in 13 of 20 cells, and with the dynamic cache 3% to 4% in 4 of 20. The others show no clear difference.

### Complete text

<!-- totals -->
| Device | Batch x prompt | No cache, seconds for 16, 32 and 64 new tokens | Dynamic cache, seconds for 16, 32 and 64 new tokens | Static cache, seconds for 16, 32 and 64 new tokens |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 0.43 / 0.89 / 1.95 | 0.18 / 0.36 / 0.72 | 0.18 / 0.35 / 0.69 |
| CPU | 1 x 128 | 0.69 / 1.40 / 3.01 | 0.21 / 0.40 / 0.77 | 0.20 / 0.38 / 0.72 |
| CPU | 1 x 256 | 1.13 / 2.31 / 4.87 | 0.25 / 0.44 / 0.84 | 0.23 / 0.41 / 0.77 |
| CPU | 1 x 512 | 2.23 / 4.52 / 9.33 | 0.33 / 0.54 / 0.96 | 0.30 / 0.48 / 0.85 |
| CPU | 1 x 960 | 4.14 / 8.36 / 17.13 | 0.48 / 0.72 / 1.22 | 0.44 / 0.63 / 1.02 |
| CPU | 2 x 128 | 1.14 / 2.42 / 5.34 | 0.55 / 1.06 / 2.09 | 0.53 / 1.02 / 2.01 |
| CPU | 2 x 512 | 4.29 / 8.71 / 17.99 | 0.80 / 1.38 / 2.57 | 0.75 / 1.27 / 2.29 |
| CPU | 4 x 128 | 2.13 / 4.47 / 9.86 | 0.61 / 1.13 / 2.23 | 0.59 / 1.09 / 2.09 |
| CPU | 4 x 512 | 8.41 / 17.31 / 36.50 | 1.09 / 1.71 / 2.96 | 1.02 / 1.56 / 2.65 |
| CPU | 4 x 960 | 16.66 / 34.20 / 70.54 | 1.72 / 2.62 / 4.42 | 1.49 / 2.08 / 3.26 |
| Apple GPU | 1 x 32 | 0.17 / 0.36 / 0.81 | 0.11 / 0.22 / 0.43 | 0.11 / 0.21 / 0.41 |
| Apple GPU | 1 x 128 | 0.29 / 0.60 / 1.30 | 0.12 / 0.23 / 0.46 | 0.11 / 0.22 / 0.43 |
| Apple GPU | 1 x 256 | 0.49 / 1.00 / 2.08 | 0.13 / 0.25 / 0.48 | 0.13 / 0.23 / 0.44 |
| Apple GPU | 1 x 512 | 0.85 / 1.73 / 3.53 | 0.17 / 0.29 / 0.55 | 0.15 / 0.26 / 0.48 |
| Apple GPU | 1 x 960 | 1.59 / 3.21 / 6.51 | 0.23 / 0.37 / 0.66 | 0.20 / 0.32 / 0.55 |
| Apple GPU | 2 x 128 | 0.48 / 1.00 / 2.17 | 0.15 / 0.28 / 0.54 | 0.14 / 0.26 / 0.51 |
| Apple GPU | 2 x 512 | 1.61 / 3.27 / 6.70 | 0.24 / 0.40 / 0.73 | 0.22 / 0.35 / 0.62 |
| Apple GPU | 4 x 128 | 0.84 / 1.77 / 3.90 | 0.18 / 0.33 / 0.64 | 0.17 / 0.30 / 0.57 |
| Apple GPU | 4 x 512 | 3.11 / 6.31 / 13.03 | 0.37 / 0.58 / 1.01 | 0.32 / 0.48 / 0.79 |
| Apple GPU | 4 x 960 | 6.09 / 12.26 / 24.97 | 0.62 / 0.92 / 1.48 | 0.53 / 0.71 / 1.06 |
<!-- end -->

<!-- total_ratios -->
| Device | Batch x prompt | Dynamic cache against no cache | Static cache against no cache | Static cache against dynamic cache |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 2.72 (2.69 to 2.72), faster | 2.81 (2.80 to 2.84), faster | 1.04 (1.03 to 1.05), faster |
| CPU | 1 x 128 | 3.91 (3.90 to 3.94), faster | 4.18 (4.06 to 4.20), faster | 1.07 (1.04 to 1.07), faster |
| CPU | 1 x 256 | 5.83 (5.59 to 5.86), faster | 6.36 (6.10 to 6.40), faster | 1.09 (1.09 to 1.10), faster |
| CPU | 1 x 512 | 9.73 (9.53 to 9.79), faster | 10.99 (10.77 to 11.01), faster | 1.13 (1.13 to 1.13), faster |
| CPU | 1 x 960 | 14.16 (13.90 to 14.49), faster | 16.75 (16.62 to 17.09), faster | 1.19 (1.18 to 1.20), faster |
| CPU | 2 x 128 | 2.56 (2.55 to 2.57), faster | 2.66 (2.65 to 2.66), faster | 1.04 (1.03 to 1.04), faster |
| CPU | 2 x 512 | 7.01 (6.98 to 7.10), faster | 7.83 (7.81 to 7.96), faster | 1.12 (1.11 to 1.12), faster |
| CPU | 4 x 128 | 4.44 (4.29 to 4.61), faster | 4.73 (4.63 to 4.89), faster | 1.07 (1.05 to 1.08), faster |
| CPU | 4 x 512 | 12.33 (12.09 to 12.55), faster | 13.79 (13.38 to 14.33), faster | 1.12 (1.11 to 1.14), faster |
| CPU | 4 x 960 | 15.87 (15.58 to 16.26), faster | 21.59 (21.42 to 22.05), faster | 1.36 (1.35 to 1.38), faster |
| Apple GPU | 1 x 32 | 1.87 (1.84 to 1.88), faster | 1.95 (1.93 to 1.98), faster | 1.05 (1.05 to 1.05), faster |
| Apple GPU | 1 x 128 | 2.85 (2.79 to 2.88), faster | 3.05 (3.00 to 3.07), faster | 1.07 (1.07 to 1.07), faster |
| Apple GPU | 1 x 256 | 4.29 (4.21 to 4.39), faster | 4.70 (4.61 to 4.79), faster | 1.10 (1.09 to 1.10), faster |
| Apple GPU | 1 x 512 | 6.47 (6.47 to 6.48), faster | 7.36 (7.35 to 7.37), faster | 1.14 (1.14 to 1.14), faster |
| Apple GPU | 1 x 960 | 9.89 (9.83 to 9.92), faster | 11.91 (11.86 to 11.92), faster | 1.20 (1.20 to 1.21), faster |
| Apple GPU | 2 x 128 | 4.01 (3.96 to 4.03), faster | 4.28 (4.25 to 4.31), faster | 1.07 (1.06 to 1.08), faster |
| Apple GPU | 2 x 512 | 9.22 (9.20 to 9.23), faster | 10.79 (10.78 to 10.82), faster | 1.17 (1.17 to 1.18), faster |
| Apple GPU | 4 x 128 | 6.13 (6.13 to 6.14), faster | 6.84 (6.79 to 6.86), faster | 1.12 (1.11 to 1.12), faster |
| Apple GPU | 4 x 512 | 12.92 (12.84 to 12.98), faster | 16.60 (16.53 to 16.62), faster | 1.28 (1.28 to 1.29), faster |
| Apple GPU | 4 x 960 | 16.85 (16.46 to 17.18), faster | 23.54 (23.43 to 23.58), faster | 1.40 (1.37 to 1.43), faster |
<!-- end -->

The ratios are for 64 new tokens, with setup and prefill.

### Tokens per second

<!-- throughput -->
| Device | Batch x prompt | No cache, tokens per second | Dynamic cache, tokens per second | Static cache, tokens per second |
| --- | --- | --- | --- | --- |
| CPU | 1 x 32 | 32.6 | 90.6 | 94.0 |
| CPU | 1 x 128 | 21.2 | 86.3 | 92.7 |
| CPU | 1 x 256 | 13.1 | 82.0 | 90.5 |
| CPU | 1 x 512 | 6.9 | 76.6 | 87.9 |
| CPU | 1 x 960 | 3.7 | 65.3 | 82.3 |
| CPU | 2 x 128 | 23.9 | 62.5 | 64.9 |
| CPU | 2 x 512 | 7.1 | 54.7 | 62.2 |
| CPU | 4 x 128 | 25.9 | 119.6 | 128.4 |
| CPU | 4 x 512 | 7.0 | 102.8 | 118.3 |
| CPU | 4 x 960 | 3.6 | 72.3 | 108.8 |
| Apple GPU | 1 x 32 | 78.7 | 148.3 | 155.6 |
| Apple GPU | 1 x 128 | 49.1 | 143.4 | 153.9 |
| Apple GPU | 1 x 256 | 30.7 | 137.5 | 151.9 |
| Apple GPU | 1 x 512 | 18.1 | 127.1 | 146.9 |
| Apple GPU | 1 x 960 | 9.8 | 111.8 | 139.8 |
| Apple GPU | 2 x 128 | 58.7 | 244.5 | 261.9 |
| Apple GPU | 2 x 512 | 19.1 | 199.1 | 239.7 |
| Apple GPU | 4 x 128 | 65.4 | 428.8 | 482.6 |
| Apple GPU | 4 x 512 | 19.6 | 305.1 | 418.9 |
| Apple GPU | 4 x 960 | 10.2 | 225.0 | 362.2 |
<!-- end -->

All sequences of a batch together, without setup and prefill.

### Why a batch of 2 is slow on the CPU

<!-- rows -->
| Matrix products of one step on the CPU, median | 1 row | 2 rows | 3 rows | 4 rows | 8 rows |
| --- | --- | --- | --- | --- | --- |
| attention input, 12 times | 1.6 ms | 5.1 ms | 5.1 ms | 5.1 ms | 4.4 ms |
| attention output, 12 times | 0.6 ms | 1.7 ms | 1.7 ms | 1.7 ms | 1.7 ms |
| MLP, first layer, 12 times | 2.1 ms | 7.2 ms | 7.2 ms | 7.2 ms | 5.8 ms |
| MLP, second layer, 12 times | 2.3 ms | 7.7 ms | 7.8 ms | 7.8 ms | 7.8 ms |
| output layer | 2.7 ms | 6.7 ms | 6.8 ms | 6.8 ms | 6.8 ms |
| **All matrix products of one step** | **9.3 ms** | **28.4 ms** | **28.5 ms** | **28.5 ms** | **26.4 ms** |
<!-- end -->

With a cache, one step multiplies one row per sequence with every weight matrix. From one row to two, all products together take 19 ms longer. The whole step takes 20 ms longer (1 x 128 against 2 x 128 with the static cache), so this is nearly the whole difference. From two to eight rows, the time hardly changes. PyTorch seems to use another routine for a single row; this was not examined further. This table was measured after the others and was not planned.

### Why the dynamic cache has slow and fast steps on the CPU

<!-- faults -->
| Batch x prompt | One tensor of the cache | Dynamic cache, the new tensor needs one page more | Dynamic cache, the same number of pages | Static cache |
| --- | --- | --- | --- | --- |
| 1 x 960 | 2.8 MB | 4,255 page faults, 17.5 ms | 0 page faults, 14.7 ms | 0 page faults, 12.2 ms |
| 4 x 512 | 6.1 MB | 4,812 page faults, 42.4 ms | 402 page faults, 40.6 ms | 0 page faults, 34.5 ms |
| 4 x 960 | 11.3 MB | 16,951 page faults, 63.2 ms | 1,476 page faults, 49.5 ms | 0 page faults, 37.3 ms |
<!-- end -->

A page fault means here that macOS has to give the process a new page of 16 KB. Every step of the dynamic cache creates 24 new tensors: keys and values for 12 layers. If the block that the layer before has just freed is large enough, it is used again. If the new tensor needs one page more, fresh memory is needed. In the main measurement of 4 x 960, the median is 47 ms for steps of the first kind and 59 ms for the others.

**This needs large tensors and a lack of other free blocks.** In the main measurement, the effect is clear for 1 x 960, 2 x 512 and 4 x 960. For 4 x 512 both kinds of steps take 39 ms there, and in the table above, 13 of the 27 steps that need one page more still found almost all their memory in older blocks. For smaller caches there is no difference.

This table was measured after the others and was not planned.

### Conditions

<!-- rejected -->
| Device | Method | Measurements used | Rejected and repeated | Reasons |
| --- | --- | --- | --- | --- |
| CPU | No cache | 60 | 0 | none |
| CPU | Dynamic cache | 60 | 0 | none |
| CPU | Static cache | 72 | 0 | none |
| CPU | Static cache, 1,024 places | 12 | 0 | none |
| Apple GPU | No cache | 60 | 0 | none |
| Apple GPU | Dynamic cache | 60 | 0 | none |
| Apple GPU | Static cache | 72 | 0 | none |
| Apple GPU | Static cache, 1,024 places | 12 | 0 | none |
<!-- end -->

Every measurement started on mains power and with the thermal state "nominal". The static cache was measured twice for two cells, here and in the question about its size. The two medians differ by less than 0.5%.

**One case warmed the computer.** Without a cache, all six measurements of 4 x 960 on the CPU ended in the thermal state "fair". The tenth step was already 10% slower than the first, although the text was only 1% longer. Compared with the first step, the static cache would be 26 times as fast and not 30 times. By the rules, heat belongs to the method that makes it.

## Memory

### Memory in use

<!-- memory -->
| Device | Batch x prompt | Method | Cache, used | Cache, allocated | Highest above the weights during the prompt, of it temporary | Highest above the weights during 63 more tokens, of it temporary |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 1 x 128 | No cache | 0.0 MB | 0.0 MB | 4.4 MB, 4.4 MB | 9.6 MB, 9.6 MB |
| CPU | 1 x 128 | Dynamic cache | 13 MB | 13 MB | 13 MB, 4.3 MB | 15 MB, 1.7 MB |
| CPU | 1 x 128 | Static cache | 13 MB | 14 MB | 18 MB, 4.4 MB | 14 MB, 0.7 MB |
| CPU | 1 x 512 | No cache | 0.0 MB | 0.0 MB | 17 MB, 17 MB | 22 MB, 22 MB |
| CPU | 1 x 512 | Dynamic cache | 40 MB | 40 MB | 53 MB, 17 MB | 44 MB, 3.9 MB |
| CPU | 1 x 512 | Static cache | 40 MB | 40 MB | 57 MB, 17 MB | 41 MB, 0.7 MB |
| CPU | 1 x 960 | No cache | 0.0 MB | 0.0 MB | 31 MB, 31 MB | 36 MB, 36 MB |
| CPU | 1 x 960 | Dynamic cache | 72 MB | 72 MB | 99 MB, 31 MB | 78 MB, 6.6 MB |
| CPU | 1 x 960 | Static cache | 72 MB | 72 MB | 103 MB, 31 MB | 73 MB, 0.7 MB |
| CPU | 4 x 128 | No cache | 0.0 MB | 0.0 MB | 17 MB, 17 MB | 28 MB, 28 MB |
| CPU | 4 x 128 | Dynamic cache | 54 MB | 54 MB | 53 MB, 17 MB | 59 MB, 5.2 MB |
| CPU | 4 x 128 | Static cache | 54 MB | 54 MB | 71 MB, 17 MB | 55 MB, 1.3 MB |
| CPU | 4 x 512 | No cache | 0.0 MB | 0.0 MB | 66 MB, 66 MB | 78 MB, 78 MB |
| CPU | 4 x 512 | Dynamic cache | 162 MB | 162 MB | 210 MB, 66 MB | 176 MB, 14 MB |
| CPU | 4 x 512 | Static cache | 162 MB | 162 MB | 228 MB, 66 MB | 163 MB, 1.3 MB |
| CPU | 4 x 960 | No cache | 0.0 MB | 0.0 MB | 124 MB, 124 MB | 135 MB, 135 MB |
| CPU | 4 x 960 | Dynamic cache | 288 MB | 288 MB | 394 MB, 124 MB | 312 MB, 25 MB |
| CPU | 4 x 960 | Static cache | 288 MB | 288 MB | 412 MB, 124 MB | 289 MB, 1.3 MB |
| Apple GPU | 1 x 128 | No cache | 0.0 MB | 0.0 MB | 4.2 MB, 4.2 MB | 6.2 MB, 6.2 MB |
| Apple GPU | 1 x 128 | Dynamic cache | 13 MB | 13 MB | 14 MB, 4.9 MB | 15 MB, 1.1 MB |
| Apple GPU | 1 x 128 | Static cache | 13 MB | 14 MB | 18 MB, 4.9 MB | 14 MB, 0.2 MB |
| Apple GPU | 1 x 512 | No cache | 0.0 MB | 0.0 MB | 17 MB, 17 MB | 19 MB, 19 MB |
| Apple GPU | 1 x 512 | Dynamic cache | 40 MB | 40 MB | 53 MB, 17 MB | 46 MB, 5.1 MB |
| Apple GPU | 1 x 512 | Static cache | 40 MB | 40 MB | 58 MB, 17 MB | 41 MB, 0.7 MB |
| Apple GPU | 1 x 960 | No cache | 0.0 MB | 0.0 MB | 31 MB, 31 MB | 33 MB, 33 MB |
| Apple GPU | 1 x 960 | Dynamic cache | 72 MB | 72 MB | 98 MB, 31 MB | 79 MB, 6.8 MB |
| Apple GPU | 1 x 960 | Static cache | 72 MB | 72 MB | 103 MB, 31 MB | 72 MB, 0.2 MB |
| Apple GPU | 4 x 128 | No cache | 0.0 MB | 0.0 MB | 17 MB, 17 MB | 25 MB, 25 MB |
| Apple GPU | 4 x 128 | Dynamic cache | 54 MB | 54 MB | 53 MB, 17 MB | 67 MB, 13 MB |
| Apple GPU | 4 x 128 | Static cache | 54 MB | 54 MB | 71 MB, 17 MB | 55 MB, 0.8 MB |
| Apple GPU | 4 x 512 | No cache | 0.0 MB | 0.0 MB | 67 MB, 67 MB | 74 MB, 74 MB |
| Apple GPU | 4 x 512 | Dynamic cache | 162 MB | 162 MB | 210 MB, 66 MB | 177 MB, 15 MB |
| Apple GPU | 4 x 512 | Static cache | 162 MB | 162 MB | 230 MB, 68 MB | 165 MB, 2.8 MB |
| Apple GPU | 4 x 960 | No cache | 0.0 MB | 0.0 MB | 124 MB, 124 MB | 133 MB, 133 MB |
| Apple GPU | 4 x 960 | Dynamic cache | 288 MB | 288 MB | 395 MB, 125 MB | 312 MB, 24 MB |
| Apple GPU | 4 x 960 | Static cache | 288 MB | 288 MB | 412 MB, 124 MB | 289 MB, 0.8 MB |
<!-- end -->

Median of three runs, above what the process held before the text: the weights and what the libraries keep. The dynamic cache holds only the prompt while it is calculated, so its temporary part is counted above that. The value of the counter was read after every operation.

PyTorch reserves memory on the GPU in large blocks: 1.0 GB in every case, but 2.0 GB with the dynamic cache for 4 x 960. The reason was not examined.

### Process memory on the CPU

<!-- process -->
| Batch x prompt | Method | Process before the text | Highest during the prompt (lowest to highest of three runs) | Highest during 63 more tokens |
| --- | --- | --- | --- | --- |
| 1 x 128 | No cache | 702 MB | 702 MB (702 to 702) | 711 MB (710 to 711) |
| 1 x 128 | Dynamic cache | 702 MB | 702 MB (702 to 702) | 704 MB (703 to 704) |
| 1 x 128 | Static cache | 702 MB | 716 MB (715 to 716) | 716 MB (715 to 716) |
| 1 x 512 | No cache | 702 MB | 714 MB (714 to 714) | 720 MB (720 to 723) |
| 1 x 512 | Dynamic cache | 702 MB | 714 MB (714 to 714) | 702 MB (702 to 702) |
| 1 x 512 | Static cache | 702 MB | 755 MB (754 to 755) | 743 MB (742 to 743) |
| 1 x 960 | No cache | 702 MB | 735 MB (735 to 735) | 741 MB (741 to 741) |
| 1 x 960 | Dynamic cache | 702 MB | 803 MB (802 to 803) | 780 MB (780 to 780) |
| 1 x 960 | Static cache | 702 MB | 807 MB (807 to 807) | 774 MB (774 to 774) |
| 4 x 128 | No cache | 702 MB | 714 MB (714 to 714) | 733 MB (732 to 733) |
| 4 x 128 | Dynamic cache | 702 MB | 714 MB (714 to 714) | 765 MB (765 to 765) |
| 4 x 128 | Static cache | 702 MB | 768 MB (768 to 768) | 765 MB (765 to 765) |
| 4 x 512 | No cache | 702 MB | 773 MB (773 to 773) | 786 MB (786 to 786) |
| 4 x 512 | Dynamic cache | 702 MB | 916 MB (916 to 917) | 878 MB (878 to 878) |
| 4 x 512 | Static cache | 702 MB | 935 MB (935 to 935) | 873 MB (873 to 873) |
| 4 x 960 | No cache | 702 MB | 834 MB (834 to 834) | 847 MB (847 to 847) |
| 4 x 960 | Dynamic cache | 702 MB | 1,104 MB (1,096 to 1,104) | 1,014 MB (1,014 to 1,014) |
| 4 x 960 | Static cache | 702 MB | 1,122 MB (1,122 to 1,122) | 999 MB (999 to 999) |
<!-- end -->

This is what macOS charges to the process. **It hides small tensors:** the dynamic cache for 1 x 512 holds 40 MB, but the process does not grow by them, because macOS already keeps free blocks for it. [protocol_addition.md](../protocol_addition.md) explains this. No conclusion rests on this table.

## What turned out differently

- **Memory in use on the CPU was added,** before any final measurement. The reason is in [protocol_addition.md](../protocol_addition.md). A first memory run was stopped after nine measurements, and its values were not used.
- **One case missed the check of the memory.** When the text is finished, the memory in use may have grown only by the cache and 4 MB. On the GPU, it grew by 7.9 MB more than the dynamic cache for 4 x 128, in all three runs. The reason was not examined. All other cases stay within the limit.
- **The tables about matrix products and page faults were added afterwards,** to explain two unexpected values.
- Everything else follows the rules.

## Files

| File | Content |
|---|---|
| `latency.jsonl` | Every measurement with every single step, the conditions before and after it, and the reason if it was rejected |
| `latency_environment.json` | Machine, software, checkpoint, and every start of the program |
| `latency.csv` | The values of all cells for a spreadsheet |
| `memory.json` | All 126 memory measurements |
| `parity.json` | Comparison with Hugging Face, cache against no cache, and the greedy texts |
| `explain.json` | Times of the matrix products of a step, and time and page faults of single steps |
| `figures.json` | Which raw files the figures were drawn from |
