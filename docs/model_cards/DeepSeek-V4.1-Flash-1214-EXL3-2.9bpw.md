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
values are initial values, not measurements. The template sets
`engine.engram_source: "deepseek-ai/DeepSeek-V4.1-Flash-1214"`; that
repository must be in every node's model cache, and its shards 47 and 48
supply the Engram tables. The base release's `dgpp_engram_tables.json`
sidecar serves unchanged.

The pack is 196.54 GiB, or about 98.3 GiB of weights per rank at world 2
before the KV pool, the prefix cache and the workspaces. The template's
memory plan and the largest context it fits at its slot count are to be
recorded with the validation below.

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
world-2 boot, clean full build and ctest) are complete. The transcript battery and
performance measurement remain.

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
  `2+2` with `4` with thinking disabled. These are first-run observations, not a
  benchmark row.
- Clean full gate (the committed tree `225edb02`, release `0.4.6+g225edb02d1a6`):
  `cmake --preset ci -DDGPP_ENABLE_VIDEO=OFF`, all targets built, `ctest -j 1` on the
  idle GPU — 99% passed, 2 of 523 failed: `minimax_native_attention_test` and
  `minimax_native_moe_test`, both `ModuleNotFoundError: torch` (the dev venv has no
  optional PyTorch); the MiMo tokenizer/chat-template tests skip because the store
  does not cache MiMo. The dsv41 `exl3_1214` unit/loader/engram/model/forward/decode/
  tp/engine suites and the EXL3 MoE/GEMV kernel tests pass. Both ranks are alive on the
  clean release; `/v1/models` serves the pack at 524,288 context, text only, and `2+2`
  answered `4` with thinking disabled. The transcript battery against a named
  reference and any performance measurement are not done yet. Fabric evidence:
  `dgpp-cluster down` reported identical op-stream md5s across both ranks
  (`3769ec280c63bb93fa7cf8174f4d3b5f`).

## License and attribution

The EXL3 format, its `mul1` codebook and the decoding procedure follow
exllamav3 (MIT, Turboderp; [docs/licenses/exllamav3.md](../licenses/exllamav3.md)).
The engine's kernels, loader and reference are DGPP's own implementations
of that contract. The weights are the re-pack's authors' redistribution of
DeepSeek's release under the terms stated in the pack's repository.
