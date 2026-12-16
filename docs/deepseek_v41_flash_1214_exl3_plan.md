# DeepSeek-V4.1-Flash-1214 in EXL3 2.9 bpw (LibertAIDAI pack) — plan and record (2026-12-16)

Status: ported and validated on the branch; the upstream PR and the store kit remain. The checkpoint census and format contract below come from the
pack's `exl3_k_map.json`, `quantization_config.json` (47,005 tensor groups) and
safetensors headers read over HTTP range requests, and from the base checkpoint's
Engram shards. Numbers that are not measured on the fabric say so.

References: <https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw>
(the pack), the base release <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214>
(the Engram tables; the pack names revision `8108c1f477ea07125394e8be834696f6f9b13cfe`,
the staged snapshot is `1589ebaad349c28fa53ee02584ff0b48c1728522`),
[deepseek_v41_flash_exl3_plan.md](deepseek_v41_flash_exl3_plan.md) (the 1017 EXL3 pack
and the format this one extends), [deepseek_v41_flash_plan.md](deepseek_v41_flash_plan.md)
(the family) and [adding_a_model.md](adding_a_model.md).

## 0. Summary

The pack is the 1214 release quantized to **2.90 bpw** by exllamav3 1.6.7
(`mul1` codebook, `out_scales: always`): 196.54 GiB, 45 safetensors shards,
196.54 GiB / 2 ≈ 98.3 GiB of weights per rank at TP=2. Every projection,
expert, head and draft matrix is an EXL3 matrix except the cases below.
The model is the existing `dsv41` family: no new architecture. No new kernel
bodies are needed; the EXL3 MoE decode dispatch needs a few template
instantiations for the shared-expert widths this pack uses.

It follows the 1017 EXL3 pack's layout with these differences, all of which the
current dsv41 EXL3 path refuses or mis-reads:

| Site | This pack | Current dsv41 EXL3 path |
|---|---|---|
| `indexer.wk` (layers 2, 8, 14, 20) | F16 `weight`; the k-map says width **16** | expects an EXL3 trellis; k-map widths 1..8 only |
| `engram.wkv` (layers 1, 14) | F16 `weight`; the k-map says width **16** | expects an EXL3 trellis |
| `engram.q_weight` / `k_weight` | **BF16** in the safetensors (the card says FP32) | expects F32, then converts to BF16 |
| layer 0 attention `wq_a`, `wkv` | 6-bit trellis, all other attention 5-bit; no per-layer attention field in the k-map | one `attn_default` for all layers |
| layer 29 shared experts | mixed: `w1`/`w3` 4-bit, `w2` 5-bit; `shared_overrides` holds a note, not a width | one shared width per layer; parser rejects the note |
| rest | routed 3 (layers 18-22: 2), shared 4 on 11-28 / 5 elsewhere, attention 5, compressor 5, indexer `wq_b` 5, head 6, MTP 4 | supported widths 2..6, 8 |

The Engram tables are not in the pack; they are the base repo's shards 47/48.
The staged `1589ebaa` snapshot is file-identical to the pack's `8108c1f`
reference for `config.json`, `tokenizer.json` and both shards (same LFS
sha256), so the base snapshot and `dgpp_engram_tables.json` are reused.

## 1. Checkpoint census

`quantization_config.json` has 47,005 tensor groups; the safetensors index has
4,836 MTP tensors that the manifest does not list, so widths for those come from
the headers. The width of a trellis matrix is `shape[2] / 16`.

| Class | Stored | Width |
|---|---|---|
| Routed experts (`layers.N.ffn.experts.E.w1/w2/w3`) | EXL3 | 3, layers 18-22: 2 |
| Shared experts | EXL3 | 5 on layers 0-10 and 30-39; 4 on 11-28; layer 29: w1/w3 4, w2 5 |
| Attention (`wq_a`, `wq_b`, `wkv`, `wo_a.slice.0..7`, `wo_b`) | EXL3 | 5; layer 0 `wq_a` and `wkv`: 6 |
| KV compressor (`wkv` on 2, 8, 14, 20; `wgate` on 2, 8, 14 — layer 20 has ratio 1) | EXL3 | 5 |
| Indexer `wq_b` (2, 8, 14, 20, 24, 28, 32, 36) | EXL3 | 5 |
| Indexer `wk` (2, 8, 14, 20) | **F16** | 16 (native) |
| Engram `wkv` (1, 14) | **F16** | 16 (native) |
| Engram `q_weight` / `k_weight` | **BF16** | 16-bit |
| Output head | EXL3 | 6 |
| MTP routed experts, attention, shared, `main_proj` | EXL3 | 4 |
| Embedding, vision, norms, routers | native | as before |

`exl3_k_map.json`: codebook `mul1`, multiplier/marker set, routed per layer,
shared per layer (values 4/5), `shared_overrides: {"29": {"note": ...}}`,
engram `{"1": 16, "14": 16}`, `mtp_bits: 4`, `head_bits: 6`,
`attn_default: 5`, `indexer_wk_bits: 16`, `num_hidden_layers: 40`.

## 2. Format contract and design

- Load the checkpoint's native format; no requantization at load. The six F16
  modules are carried as F16 and converted to the engine's BF16 compute dtype at
  load with the existing checked conversion. Verified on the real pack: the
  full `indexer.wk` of layer 2 and three 1M-value ranges of each `engram.wkv`
  are BF16-exact under the loader's f16->f32->bf16 round-trip, so the checked
  loader accepts them. The 1017 pack stored these sites as EXL3 at 6/8 bpw;
  F16 is closer to the source.
- The pack's shipped `exl3_k_map.json` is underspecified (no layer 0 attention
  override, a note instead of a width in `shared_overrides["29"]`, no Engram
  q/k dtype). A generator (`tools/dsv41_1214_kmap.py`) derives an augmented
  **schema v2** map from the safetensors headers and writes it as
  `exl3_k_map.json` beside `config.json`; the loader reads it. The 1017 schema
  (no `schema_version`) keeps parsing unchanged. Added fields: `attn` per-layer
  per-site widths, `shared_experts` per-layer `w1`/`w2`/`w3`, width `16` =
  native F16 allowed only for `indexer_wk_bits` and `engram`, and
  `engram_qk_dtype` (`f32` default, `bf16` for this pack).
- Slots for the native weights are added beside the EXL3/fp8 members of the
  engram and CSA2 layer weights; the existing BF16 GEMM kernels serve them
  (`indexer.wk` already has a BF16 path; Engram `wkv` gets a native branch in
  `project()`). No new kernel bodies.
- **Shared-expert widths are not loader-only.** The MoE path assumes one shared
  width for `w1/w2/w3`, and the EXL3 decode dispatch compiles only specific
  `(routed, shared)` pairs. This pack needs `(3,5)` (layers 0-10, 30-39),
  `(3,4)` (11-28 and layer 29 gate/up), and `(2,4)` (layers 18-22): new
  template instantiations of existing kernel bodies plus splitting the shared
  width into gate/up (`w1`/`w3`) and down (`w2`) in `moe_layer.cpp`. This is a
  shared-code change and needs its own commit and `glm_moe_test` coverage.
- Engine keys: none (no lossy conversion and no new computation choice). If a
  key turns out to be needed it is plumbed the seven ways of
  [adding_a_model.md](adding_a_model.md#4-engine-keys-exact-defaults).

## 3. Deployment

World size 2 on the two Sparks, tensor parallel over the ConnectX-7 fabric,
524288-token context to start. The base cache is the store's HF cache; the
template is a new `deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.9bpw_w2.example.json`
(one per model, quantization and world size) registered in the portability
test and the deploy table. The store kit, router manifest and memory plan are
the operator's side, as for the 1017 EXL3 kit.

## 4. Port record

- 2026-12-16: pack census and header survey; base revision comparison
  (`8108c1f` vs `1589ebaa`: identical config, tokenizer, shards 47/48);
  layout deviations recorded in §0. Fork branch `deepseek-v41-1214-exl3-pack`.
- 2026-12-16: F16 exactness verified under the loader's round-trip (full layer-2
  `indexer.wk`; 3 x 1M-value ranges of each `engram.wkv`) — all values pass.
  Engram q/k are BF16 in the headers (the card says F32); MTP dense is 4-bit in
  the headers (the card says 6).
- 2026-12-16: code survey complete. Schema v2 design fixed (§2); missing decode
  width pairs are `(3,5)`, `(3,4)`, `(2,4)`. Next: schema/binding/loader changes,
  then fixture and template.
- 2026-12-16: implementation complete on the branch: the schema v2 parser and the
  augmented k-map generator (`tools/dsv41_1214_kmap.py`), per-site attention and
  per-matrix shared widths, native F16 `indexer.wk` / `engram.wkv`, BF16 Engram
  q/k, the shared-MoE width split with the decode pairs, the optional draft
  `gate.bias_vl`, the reference-dump update, the `exl3_1214` fixture/tests and the
  world-2 template. Real-pack bind check: expected 192,481, matched 192,478, 0
  missing/dtype/shape/unexpected, 3 optional draft `bias_vl`, 47,894 EXL3
  matrices, 2 Engram tables, 266 vision tensors skipped.
- 2026-12-16: memory plan for the template (world 2, 524288 context, 2 slots, 3 GiB
  prefix) fits: 107.49 GiB (104.34 device + 3.14 pinned) + 1.45 GiB driver page
  records; rank 0 left 2.49 GiB of 111.43 GiB, rank 1 7.91 GiB of 116.85 GiB;
  model weights 98.95 GiB/rank.
- 2026-12-16: the world booted on both nodes, READY at 402 s. The 189.13 GiB
  Engram tables are mmap'ed from the base snapshot; the graph engine left 4.27 GiB
  (rank 0) and 8.13 GiB (rank 1) of device memory free. The first greedy completion
  (38 prompt / 24 generated) took 0.6 s (prefill 218 ms, decode 58.6 tok/s, MTP
  accept p1 88% p2 75% p3 33% p4 50% p5 100%); `2+2` answered `4` with thinking
  disabled. The new dsv41 `exl3_1214` variants and the EXL3 MoE/GEMV kernel tests
  pass. `dgpp-cluster down` reported identical op-stream md5s across both ranks
  (`3769ec280c63bb93fa7cf8174f4d3b5f`).
- 2026-12-16: clean full gate on the committed tree `225edb02` (based on upstream
  `ebb753ab`): `cmake --preset ci -DDGPP_ENABLE_VIDEO=OFF` built all targets
  (BUILD_RC=0), `ctest -j 1` on the idle GPU passed 99% (2 of 523 failed:
  `minimax_native_attention_test` and `minimax_native_moe_test`, both missing the
  optional torch in the dev venv; the MiMo tokenizer/chat-template tests skip
  because the store does not cache MiMo). The clean release is
  `0.4.6+g225edb02d1a6`; a boot of it reached READY in 44 s (the first boot took
  402 s). Both ranks are alive; `/v1/models` serves the pack at 524,288 context,
  text only, and `2+2` answers `4` with thinking disabled. The transcript battery
  and the benchmark campaign are complete: source `44edf0b5`, binary
  `88599ad159b8ea71` (`0.4.6+g225edb02d1a6`), one `serve_campaign.py run`
  (16:36–18:07 UTC) with the plain boot and the six mode boots; the row set is in
  [docs/benchmarks.md](benchmarks.md) and the card's measured section, with every
  rank at `VmSwap` zero before and after, zero cached tokens, 8/8 matching
  operation streams, 5/5 plain/default transcripts, 9/9 API checks, isolation
  identical, and quality 160/164 HumanEval / 292/300 GSM8K / 100/100 extraction.
  The launches were direct (`--no-swap-scope`) because the site's systemd user
  scope terminates the peer rank during the resident-image load. The upstream PR
  and the store kit remain.
