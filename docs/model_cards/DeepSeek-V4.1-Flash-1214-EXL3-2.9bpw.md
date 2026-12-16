# DeepSeek-V4.1-Flash-1214 EXL3 2.9 bpw on DGPP

This documents how DGPP, a C++/CUDA inference engine for DGX Spark, serves
[LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw),
an EXL3 trellis re-pack of
[DeepSeek-V4.1-Flash-1214](DeepSeek-V4.1-Flash-1214.md) made with
exllamav3 1.6.7 (codebook `mul1`, `out_scales: always`, 45 safetensors
shards, 196.54 GiB). The pack names the base release's revision
`8108c1f477ea07125394e8be834696f6f9b13cfe`. The engine decodes the trellis
inside its projection kernels: no dequantization pass, no intermediate
checkpoint, the pack as published. The port's plan, format contract and
record are in
[docs/deepseek_v41_flash_1214_exl3_plan.md](../deepseek_v41_flash_1214_exl3_plan.md).

## The checkpoint, as loaded

Every projection of the model is one EXL3 matrix, except the native sites
listed below. An EXL3 matrix is a `trellis` of int16 words, an input scale
vector `suh` (f16, per input channel) and an output scale vector `svh`
(f16, per output channel), under the `mul1` codebook (its marker tensor is
checked at load). The bit widths come from an `exl3_k_map.json` beside
`config.json`:

| Class | Stored | Width |
|---|---|---|
| Routed experts | EXL3 | 3; layers 18-22: 2 |
| Shared experts | EXL3 | 5 on layers 0-10 and 30-39, 4 on 11-28; layer 29: `w1`/`w3` 4, `w2` 5 |
| Attention (`wq_a`, `wq_b`, `wkv`, `wo_a.slice.0..7`, `wo_b`) | EXL3 | 5; layer 0 `wq_a` and `wkv`: 6 |
| Compressor `wkv`, and `wgate` on layers 2, 8 and 14 | EXL3 | 5 |
| Indexer `wq_b` (layers 2, 8, 14, 20, 24, 28, 32 and 36) | EXL3 | 5 |
| Indexer `wk` (layers 2, 8, 14 and 20) | F16 | 16 (native) |
| Engram `wkv` (layers 1 and 14) | F16 | 16 (native) |
| Engram `q_weight` and `k_weight` (layers 1 and 14) | BF16 | 16-bit |
| Output head | EXL3 | 6 |
| MTP routed experts, attention, shared experts and `main_proj` | EXL3 | 4 |
| Embedding, vision, norms, routers | native | as before |

The pack's shipped map is underspecified: it has no layer 0 attention
override, a note instead of a width in `shared_overrides["29"]`, and no
Engram q/k dtype. The fork's `tools/dsv41_1214_kmap.py` derives a schema
version 2 map from the safetensors headers instead, with per-layer per-site
attention widths (`attn`), per-matrix shared widths (`shared_experts`),
native markers (`16`) for the indexer `wk` and Engram `wkv` sites, and
`engram_qk_dtype`. The generator writes it as `exl3_k_map.json` beside
`config.json`. The 1017 map schema keeps parsing unchanged.

The pack card lists the Engram `q_weight` and `k_weight` as FP32 and the MTP
dense matrices as 6-bit. The safetensors headers store the Engram weights as
BF16 and every MTP matrix at 4 bits. The pack also ships no Engram tables:
they are the base release's shards 47 and 48, and the deployment names the
base release through `engine.engram_source`. The vision tower is BF16 in
the pack and is skipped, as in the 1017 EXL3 pack. Everything else
(tokenizer, prompt renderer, DSML tool calls, cache formats) is the 1214
release's.

## The numerics

A product with an EXL3 matrix is `svh ∘ H_N (H_K (x ∘ suh) · W_inner)`
with 128-point Hadamard rotations over √128 on both axes and `W_inner` the
codebook values. The arithmetic is the one the
[1017 EXL3 card](DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw.md) documents: the
bf16 activation row is scaled, rotated and rounded to fp16 once, the
codebook product accumulates in fp32 on the tensor cores, and the outputs
are rotated and rounded once at the site. This pack changes which tensors
are EXL3 and how the loader and dispatch select them, not the EXL3 chain.

The six F16 sites (indexer `wk` on four layers and Engram `wkv` on two)
keep the pack's native format. The loader opens them through the existing
checked F16 to BF16 conversion, so no value rounds, and refuses a site whose
values are not exactly representable in BF16. The indexer `wk` uses the
existing BF16 GEMM path. Engram `wkv` gets a native branch in `project()`
over the same BF16 kernels. Engram `q_weight` and `k_weight` are already
BF16. No new kernel bodies and no new engine keys are needed.

The mixed shared-expert widths need new template instantiations of the
existing EXL3 decode kernels: `(3, 5)`, `(3, 4)`, `(2, 4)` and `(2, 5)`.
Layer 29 splits its shared gate and up matrices (`w1` and `w3`, 4 bits)
from its down matrix (`w2`, 5 bits), so a layer can use two pairs. The
1017 width pairs and the uniform test pairs remain.

## Serving

Two DGX Spark nodes, tensor parallel, the world-size-2 template
[deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.9bpw_w2.example.json](../../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.9bpw_w2.example.json):
two request slots, a 524,288-token KV pool, a 3 GiB prefix cache and the
five-draft DSpark block with the per-request verify schedule. The template
starts with bounded prefill, the checkpoint's 512 index selections per
query and a 32,768-token default output budget. The template's MTP timing
values are the 1214 family's initial values, not measurements on this pack; the
fixed-depth mode rows in the measured section below give the pack's curve. The
template sets
`engine.engram_source: "deepseek-ai/DeepSeek-V4.1-Flash-1214"`; that
repository must be in every node's model cache, and its shards 47 and 48
supply the Engram tables. The base release's `dgpp_engram_tables.json`
sidecar serves unchanged.

The pack is 196.54 GiB, or about 98.3 GiB of weights per rank at world 2
before the KV pool, the prefix cache and the workspaces. The template's
memory plan is in the validation below; the 512K context matrix in the measured
section reaches 523,795 prompt tokens.

## Prepare the checkpoint

Cache the pack on every node. Cache the base release
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on every node as well; its shards 47 and 48 hold the Engram tables. The pack
names base revision `8108c1f477ea07125394e8be834696f6f9b13cfe`. The staged
snapshot `1589ebaad349c28fa53ee02584ff0b48c1728522` is file-identical to
that revision for `config.json`, `tokenizer.json` and both Engram shards
(same LFS sha256), so either snapshot serves.

Generate the schema version 2 width map once per pack snapshot on rank 0.
The tool verifies the layout against the safetensors headers and replaces
the underspecified shipped map:

```sh
.venv/bin/python tools/dsv41_1214_kmap.py --pack-dir /path/to/1214-exl3-snapshot
```

The tool writes `exl3_k_map.json` beside `config.json` in that snapshot.
It needs only the Python standard library. Its verification report goes to
stderr, and it writes the map only when the checks pass. With no
`--pack-dir`, it fetches the pack's config, index and shard headers with
HTTP range requests and writes the map beside the cached config.

The Engram sidecar and tables come from the base release. If the base
snapshot has no `dgpp_engram_tables.json` yet, generate it once from the
repository or extracted package root with
[site settings](../configuration.md) configured:

```sh
.venv/bin/python -m pip install 'tokenizers>=0.22,<0.24' numpy
.venv/bin/python tools/dsv41_engram_tables.py --model deepseek-ai/DeepSeek-V4.1-Flash-1214
```

The pack does not carry the tables. To place the Engram tables on local
NVMe, set `DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"` in `.env` as the
[1214 base card](DeepSeek-V4.1-Flash-1214.md#prepare-the-checkpoint)
describes. The template already sets `engine.engram_source` to the base
release.

## Validation

The checkpoint-header census and the engine validation (bind check, memory plan,
world-2 boot, clean full build and ctest) are complete; the transcript battery and
the benchmark campaign are in the [measured section](#measured-2026-12-16-two-nodes-the-campaign-of-record)
below.

The census read all 45 shards and matched 192,474 tensors, 47,894 of them
EXL3 matrices, against the binding: every width and dtype matched. It
checked the shipped k-map and identified the two schema version 2 gaps: no
layer 0 attention override and no width for layer 29's `w2`. It compared
the base revision's files (`config.json`, `tokenizer.json`, and shards 47
and 48 are identical between `8108c1f` and `1589ebaa`). The headers confirm
the six F16 modules. The full layer-2 `indexer.wk` and three 1M-value
ranges of each `engram.wkv` are BF16-exact under the loader's round-trip.

Engine results (2026-12-16):

- Real-pack bind check: expected 192,481 | matched 192,478 | missing 0 | dtype 0 |
  shape 0 | unexpected 0 | optional 3 (the draft `mtp.{0,1,2}.ffn.gate.bias_vl`
  tensors the pack omits; the loader never reads them) | 47,894 EXL3 matrices |
  2 Engram tables | 266 vision tensors skipped.
- Memory plan (`--memory-plan`, world 2, 524288 context, 2 slots, 3 GiB prefix):
  107.49 GiB total (104.34 GiB device + 3.14 GiB pinned) + 1.45 GiB of driver page
  records; rank 0 left 2.49 GiB of 111.43 GiB available, rank 1 7.91 GiB of
  116.85 GiB. Model weights are 98.95 GiB per rank.
- Boot: the first two-node boot reached READY at 402 s; a later boot of the clean
  release reached READY in 44 s with the pages warm. The 189.13 GiB Engram tables are
  mmap'ed from the base snapshot. The graph engine left 4.27 GiB (rank 0) and
  8.13 GiB (rank 1) of device memory free.
- First completion on the booted world: 38 prompt tokens and 24 generated tokens in
  0.6 s (prefill 218 ms, decode 58.6 tok/s, 49 ms/pass, 2.88 tok/pass; MTP
  acceptance p1 88%, p2 75%, p3 33%, p4 50%, p5 100%). A 14-token prompt answered
  `2+2` with `4` with thinking disabled. These are first-run observations; the
  measured row set is below.
- Clean full gate (the committed tree `225edb02`, release `0.4.6+g225edb02d1a6`):
  `cmake --preset ci -DDGPP_ENABLE_VIDEO=OFF`, all targets built, `ctest -j 1` on the
  idle GPU — 99% passed, 2 of 523 failed: `minimax_native_attention_test` and
  `minimax_native_moe_test`, both `ModuleNotFoundError: torch` (the dev venv has no
  optional PyTorch); the MiMo tokenizer/chat-template tests skip because the store
  does not cache MiMo. The dsv41 `exl3_1214` unit/loader/engram/model/forward/decode/
  tp/engine suites and the EXL3 MoE/GEMV kernel tests pass. Both ranks are alive on the
  clean release; `/v1/models` serves the pack at 524,288 context, text only, and `2+2`
  answered `4` with thinking disabled. The transcript battery and the benchmark
  campaign are in the measured section below. Fabric evidence:
  `dgpp-cluster down` reported identical op-stream md5s across both ranks
  (`3769ec280c63bb93fa7cf8174f4d3b5f`).

## Measured (2026-12-16, two nodes): the campaign of record

The full row set of [benchmarks](../benchmarks.md) on source `44edf0b5`, binary
`88599ad159b8ea71` (`0.4.6+g225edb02d1a6`), the two-node template as shipped (the
524,288-token pool, two slots, the per-request DSpark block up to depth 5 and the
1214 family's initial 5.2 / 31.1 ms verify-schedule constants), in one
`serve_campaign.py run` (16:36–18:07 UTC) with the plain boot and the six mode
boots: five classes at C1/C2/C4/C8, three cold probes each at 512/2K/8K/32K, the
context matrix through 512K, the 564-item quality set at two slots, the API,
greedy-transcript and isolation checks. Every rank at `VmSwap` zero before and
after, zero cached tokens in the 12 cold probes, matching operation streams in
8/8 launches, the plain boot's transcripts identical to the default's in 5/5
classes, 9/9 API checks, isolation identical. The launches were direct
(`--no-swap-scope`): this site's systemd user scope terminates the peer rank during
the resident-image load; the campaign's per-rank `VmSwap` and binary-hash checks at
both ends passed. The site's serving model was down for the window and restored
once after the run.

| | EXL3 2.9 bpw, two slots (`88599ad159b8ea71`) |
|---|---|
| C1 decode tok/s (prose / code / JSON / math / chat) | 49.2 / 75.3 / 95.7 / 76.4 / 46.8 |
| Decode tok/s by concurrency, C1 / C2 / C4 / C8 | 46.8–95.7 / 69.6–124.1 / 67.2–113.6 / 66.7–113.8 |
| Wall tok/s, C1 / C2 / C4 / C8 | 45.2–88.4 / 67.4–115.9 / 64.9–106.5 / 64.3–106.3 |
| Cold prefill s, 512 / 2K / 8K / 32K | 0.630 / 2.554 / 9.748 / 41.573 |
| Context decode ms a pass (tok/s), short / 32K / 64K / 128K / 256K / 512K | 47.12 (67.7) / 52.62 (71.3) / 55.45 (68.6) / 56.27 (58.9) / 55.38 (58.3) / 61.49 (58.4) |
| Context prefill s, short / 32K / 64K / 128K / 256K / 512K | 0.247 / 27.882 / 57.660 / 118.330 / 252.816 / 624.499 |
| Decode modes, C1 tok/s: plain / DSpark 1 / 2 / 3 / 4 / 5 / adaptive | 35.1–35.1 / 43.8–53.2 / 46.8–68.6 / 46.2–82.0 / 42.2–87.6 / 39.5–96.5 / 46.8–95.7 |
| HumanEval / GSM8K / extraction | 160/164 / 292/300 / 100/100 |

Quality: HumanEval 160/164, GSM8K 292/300 and extraction 100/100 at two slots.
Five responses reached the 2,048-token cap (four HumanEval, one GSM8K); the
8,192-token retry completed two (both HumanEval), one passing. The plain boot's
five greedy transcripts matched the default's in every class, the API checks read
9/9 and the isolation verdict was identical. The two-node pack is level with the
four-node 1214 MXFP4/FP8 release's 157/164, 293/300 and 100/100 within the sets'
band.

The decode modes: the per-request schedule reaches 46.8–95.7 tok/s at C1; the
fixed depth 5 39.5–96.5, depth 4 42.2–87.6, depth 3 46.2–82.0, depth 2 46.8–68.6
and depth 1 43.8–53.2, against 35.1 for plain decode. The template ships the 1214
family's initial schedule constants (5.2 / 31.1 ms); these fixed-depth rows
measure the pack's own curve. Tuning the constants to it is a follow-up (the 1017
EXL3 pack measured its own 2.95 / 19.9 ms).

The 512K context bucket's 523,795-token prompt cold-prefills in 624.5 s and decodes
at 58.4 tok/s; the 12 cold prefill probes and the first request in each of the six
context buckets all reported zero cached tokens. The two-slot 512K template is the
memory-plan fit recorded in the validation; a larger pool or more slots needs a
measured plan.

## License and attribution

The EXL3 format, its `mul1` codebook and the decoding procedure follow
exllamav3 (MIT, Turboderp; [docs/licenses/exllamav3.md](../licenses/exllamav3.md)).
The engine's kernels, loader and reference are DGPP's own implementations
of that contract. The weights are the re-pack's authors' redistribution of
DeepSeek's release under the terms stated in the pack's repository.
