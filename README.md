# Vulkan vs ROCm in LM Studio on an RX 7900 XTX

How fast does a 27B model run in LM Studio on an AMD Radeon RX 7900 XTX with the
Vulkan runtime compared with the ROCm runtime, from 1k to 120k tokens of prompt?
This repository holds the measurements (`runs.csv`), a summary table
(`summary.csv`) and this write-up.

## Results

**ROCm processes prompts about 1.4 times faster, but generates tokens more slowly,
and the gap in generation grows with context length.** Every number below is the
mean of 6 independent blocks (see [Method](#method)).

| Context | Prompt | Prefill tok/s, Vulkan | Prefill tok/s, ROCm | ROCm / Vulkan | Generation tok/s, Vulkan | Generation tok/s, ROCm | ROCm / Vulkan |
|---|---|---|---|---|---|---|---|
| 64k | 1k | 640 | 879 | 1.37 | 41.0 | 38.9 | 0.95 |
| 64k | 8k | 660 | 903 | 1.37 | 39.2 | 37.0 | 0.95 |
| 64k | 32k | 568 | 786 | 1.38 | 34.5 | 31.3 | 0.91 |
| 64k | 60k | 485 | 671 | 1.38 | 32.0 | 26.4 | 0.83 |
| 128k | 1k | 638 | 871 | 1.37 | 41.0 | 38.9 | 0.95 |
| 128k | 8k | 652 | 903 | 1.38 | 38.8 | 37.0 | 0.96 |
| 128k | 32k | 562 | 784 | 1.40 | 34.4 | 31.2 | 0.91 |
| 128k | 60k | 482 | 672 | 1.40 | 31.9 | 26.4 | 0.83 |
| 128k | 120k | 363 | 512 | 1.41 | 27.2 | 19.8 | 0.73 |

"Prompt" is the length of the input; "Context" is the context window the model was
loaded with. The ratios are geometric means of the per-block ROCm / Vulkan ratios.

1. **Prefill: ROCm is 1.37-1.41 times faster** at every length, and the advantage
   grows slightly with prompt length. All 54 paired blocks lie between 1.33 and 1.41.
2. **Generation: Vulkan is faster, increasingly so with context.** ROCm generates at
   0.95 of Vulkan's speed after a 1k or 8k prompt, 0.91 after 32k, 0.83 after 60k
   and 0.73 after 120k. Again, every block agrees (the per-block ranges in
   `summary.csv` do not overlap between lengths).
3. **The loaded context window barely matters.** The same prompt runs at the same
   speed with a 64k or a 128k window, within about 1%.
4. **The results are very repeatable.** The coefficient of variation between the 6
   blocks is at most 0.96% for prefill and 1.29% for generation (median 0.35% and
   0.31%).
5. **Power, not temperature, limits the card.** During long prompts and generation
   it draws about 345 W with either runtime (board power; the card's stock limit is
   355 W). The hottest readings were 70 °C core, 97 °C hot spot and 90 °C memory.
6. **Energy follows speed.** At the same power, ROCm processes more prompt tokens per
   joule (2.33 vs 1.68 at 32k, 1.97 vs 1.41 at 60k) and Vulkan generates more tokens per
   joule (0.094 vs 0.077 at 60k, 0.079 vs 0.057 at 120k).
7. **ROCm needs a little more VRAM.** Right after loading, the whole card used
   about 19.7 GB (Vulkan) vs 20.2 GB (ROCm) at 64k, and 22.0 GB vs 22.9 GB at 128k,
   including about 1.2 GB used by Windows and other programs. No run spilled into shared memory.

### Which runtime to use

For one request, the total time is roughly prompt tokens / prefill speed + output
tokens / generation speed. With the speeds above, ROCm's faster prefill outweighs
its slower generation until the answer gets long:

| Prompt | ROCm is faster in total for answers shorter than about |
|---|---|
| 1k | 330-340 tokens |
| 8k | 2,200-2,800 tokens |
| 32k | 5,200-5,400 tokens |
| 60k | 5,200-5,400 tokens |
| 120k | 7,000 tokens |

(Each range covers the 64k and the 128k window.)

So ROCm suits long inputs with short or medium answers (summaries, retrieval,
document Q&A), and Vulkan suits long generations. This is an estimate: generation
speed was measured over the first 256 output tokens only, and it keeps falling as
the context fills.

## Method

**Hardware and software**

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX 24 GB, reference card, stock 355 W power limit, zero-RPM fan mode off |
| CPU, RAM | AMD Ryzen 7 9800X3D, 32 GB DDR5-6400 (integrated GPU disabled in LM Studio) |
| OS, driver | Windows 11 (build 26300), AMD Adrenalin 26.8.1 (driver 32.0.31041.1004) |
| LM Studio | 0.4.26 (Build 4); runtimes `llama.cpp-win-x86_64-vulkan-avx2@2.64.0` and `llama.cpp-win-x86_64-amd-rocm-avx2@2.64.0` |
| Model | Qwen3.8 27B, GGUF `Qwen3.8-27B-UD-Q4_K_M` (16.5 GB) |
| Load settings | Context 65,536 or 131,072; all layers on the GPU; flash attention on; K and V cache q8_0; batch 2048 / micro-batch 512; 1 parallel prediction; 32 context checkpoints; speculative decoding off |
| Telemetry | LibreHardwareMonitor's web server, read once per second |

**Design**

- 2 runtimes x 2 context windows x 6 blocks = **24 model loads**. Each load is one
  block, and the block is the statistical unit.
- Every load starts from scratch: all models unloaded, the runtime selected, the
  model loaded, and the settings checked through LM Studio's API.
- Each load sends one warm-up request (1k, not included in the data), then 1k, 8k,
  32k and 60k twice each, plus 120k once with the 128k window: 8 measured requests
  per 64k load and 9 per 128k load, **204 in total**. Their order within a load is
  random.
- The loads alternate runtimes in every round of four (Vulkan, ROCm, ROCm, Vulkan,
  then ROCm, Vulkan, Vulkan, ROCm, and so on). Block *k* of each runtime ran within
  minutes of the other, so they are compared as a pair, and slow changes over the
  5.5-hour session affect both runtimes alike.
- Requests go to LM Studio's native `/api/v1/chat` endpoint with thinking on,
  `max_output_tokens` 256, temperature 0 and repeat penalty 1. Every prompt starts
  with a unique `Session <random id>` line, so no prompt can reuse a cached prefix.
- Before each request, the client waited until the GPU core was at or below 55 °C
  (at most 300 s). The wait was 4.1 s on median and 16 s at most; every request
  started at 34-55 °C.
- Prefill speed = input tokens / the server's time to first token. Generation speed
  is the server's own tokens per second.

The data was collected on 5-6 November 2026 (21:37 to 02:58 UTC). Three earlier
attempts at the first ROCm load failed before sending any request (flash attention
is off by default under ROCm, which q8_0 V cache requires); they are not in the
data. An earlier, larger run of the same design on the same machine gave the same
speeds within about 1%.

## Files

### `runs.csv`

One row per measured request (204 rows). Warm-ups are not included.

| Column | Meaning |
|---|---|
| `load_seq` | Order of the load in the session, 1-24 |
| `runtime` | `vulkan` or `rocm` |
| `context_length` | Context window the model was loaded with: 65536 or 131072 |
| `block_no` | Block 1-6; the same block number of the two runtimes forms a pair |
| `prompt`, `target_tokens` | Prompt name (`1k` ... `120k`) and its nominal length |
| `rep` | Repetition within the load (1 or 2; 120k runs once) |
| `started_at_utc` | When the request was sent |
| `input_tokens` | Prompt tokens as counted by the server |
| `output_tokens`, `reasoning_tokens` | Generated tokens; always 256 and 256 |
| `server_ttft_s` | Server's time to first token (the prefill time), s |
| `prefill_tps` | `input_tokens / server_ttft_s`, tokens/s |
| `gen_tps` | Server's generation speed, tokens/s |
| `client_total_s` | Wall-clock time of the whole request at the client, s |
| `start_core_temp_c`, `cooldown_wait_s` | GPU core temperature when the request started, and how long the cool-down waited |
| `telemetry_samples` | Telemetry samples within the request (about one per second) |
| `avg_power_w`, `prefill_power_w`, `gen_power_w` | Mean board power over the whole request, before and after the first token, W |
| `max_core_temp_c`, `max_hotspot_temp_c`, `max_mem_temp_c` | Highest GPU temperatures during the request, °C |
| `max_vram_dedicated_mb`, `max_vram_shared_mb` | Highest dedicated and shared GPU memory in use (whole system), MB |
| `prefill_tokens_per_j` | `prefill_tps / prefill_power_w` |
| `gen_tokens_per_j` | `gen_tps / gen_power_w` |

### `summary.csv`

One row per context window and prompt (9 rows), with both runtimes side by side.
Speeds are means over the 6 blocks (each block averaged over its repetitions first);
`*_cv_pct` is the coefficient of variation between blocks; the ratios are geometric
means of the 6 per-block ROCm / Vulkan ratios, with their smallest and largest
value; `*_gen_power_w` and `*_gen_tokens_per_j` describe generation;
`*_peak_hotspot_c` is the highest hot-spot temperature seen.

## Limitations

- **Every answer was cut off while still thinking.** With thinking on and a
  256-token cap, all 204 requests produced 256 reasoning tokens. The speeds are not
  affected, but generation speed covers only the first 256 tokens.
- **Prefill energy for 1k and 8k prompts is not meaningful.** A 1k prefill lasts
  about 1.2-1.7 s, so it holds only one or two power samples, often from before the
  GPU ramped up (in one 1k request the only sample read 0 W, which leaves
  `prefill_tokens_per_j` empty). Use prefill energy only from 32k up. The split at
  the first token is also approximate, because the client's start time is slightly
  earlier than the server's.
- **One card, one model, one software version, one request at a time.** Results can
  change with other GPUs, quantizations, drivers or LM Studio versions, or with
  parallel requests.
- **Power is the sensor LibreHardwareMonitor calls "GPU Package"**, which on this
  card behaves as total board power. Memory figures are for the whole system's GPU
  use, not the model alone.
- **The prompts are not published.** They are five fixed text files of about 1k,
  8k, 32k, 60k and 120k tokens. Their SHA-256 hashes identify them:

  | Prompt | SHA-256 |
  |---|---|
  | 1k | `61b8e301b4df28941256ea63b69bad978beb190c3de65e9f2893a25b292cefda` |
  | 8k | `bf42aee6224bf2d1a9a7e2df9adaafeb73e9a6b9fd5cea2862eef44138de4636` |
  | 32k | `d58b6854e031dad08e8cb11927b6a86b1f19ddf15e1444904d8ade04586b46c9` |
  | 60k | `e524f28e73056e34db1ad861b47fd379fd207cd149a1cc0d88c75a4e073752a7` |
  | 120k | `890272d60f5bf2c5aa340a03e82a948b43ce52b1299b850e61933657ffa4fc8e` |

## License

The data and this text are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
