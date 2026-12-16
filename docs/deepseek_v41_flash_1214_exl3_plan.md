# DeepSeek-V4.1-Flash-1214 in EXL3 2.9 bpw (LibertAIDAI pack) — plan and record (2026-12-16)

Status: in progress. The checkpoint census and format contract below come from the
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
The model is the existing `dsv41` family: no new architecture, no new kernels
are expected.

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
| KV compressor (`wkv`, `wgate` on 2, 8, 14, 20) | EXL3 | 5 |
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
  load, the same way the existing EXL3 path converts the F32 Engram q/k. The
  1017 pack stored these two sites as EXL3 at 6/8 bpw; F16 is closer to the
  source, so the conversion is not a new quantization step.
- The k-map schema is extended backwards-compatibly (fields pending the code
  survey): per-layer attention site widths, per-matrix shared widths, and a
  native-F16 marker (`16` as the pack uses it) for `indexer.wk`/`engram.wkv`.
  A 1017 map keeps parsing unchanged.
- Slots for the native weights are added beside the EXL3/fp8 members of the
  engram and CSA2 layer weights; the existing BF16 GEMM kernels serve them, so
  no new CUDA kernels are added. The "all projections of a layer are EXL3"
  checks are relaxed only for these sites.
- The pack ships its own k-map; our generator derives the extended map from the
  pack metadata and verifies the packed values against the shipped map.
- Engine keys: none expected (no new computation choice); if a key turns out to
  be needed it is plumbed the seven ways of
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
  Next: write the schema/binding/loader changes, then the fixture and template.
