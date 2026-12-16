#pragma once
// The DeepSeek-V4.1-Flash config.json (deepseek-ai/DeepSeek-V4.1-Flash,
// transcribed 2026-09-13) as the unit tests build it. Shared by the config
// and binding tests; `config_json(from, to)` patches one anchor.
#include <stdexcept>
#include <string>

namespace dsv41_test {

inline const char* kConfig = R"JSON({
 "architectures": ["DeepseekV41ForCausalLM"],
 "model_type": "deepseek_v41",
 "dtype": "bfloat16",
 "transformers_version": "5.6.0",
 "bos_token_id": 0,
 "eos_token_id": 1,
 "pad_token_id": 2,
 "image_token_id": 129264,
 "quantization_config": {
  "quant_method": "fp8",
  "activation_scheme": "dynamic",
  "weight_block_size": [32, 32],
  "scale_fmt": "ue8m0",
  "expert_dtype": "fp4"
 },
 "text_config": {
  "model_type": "deepseek_v41_text",
  "vocab_size": 129280,
  "hidden_size": 5120,
  "moe_intermediate_size": 2304,
  "num_hidden_layers": 40,
  "num_attention_heads": 64,
  "num_key_value_heads": 1,
  "head_dim": 512,
  "qk_rope_head_dim": 64,
  "q_lora_rank": 1280,
  "o_lora_rank": 1024,
  "o_groups": 8,
  "hidden_act": "silu",
  "swiglu_limit": 10.0,
  "rms_norm_eps": 1e-20,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "initializer_range": 0.02,
  "use_cache": true,
  "tie_word_embeddings": false,
  "max_position_embeddings": 1048576,
  "rope_theta": 10000,
  "rope_scaling": {
   "rope_type": "yarn",
   "factor": 16,
   "beta_fast": 32,
   "beta_slow": 1,
   "original_max_position_embeddings": 65536
  },
  "n_routed_experts": 384,
  "n_shared_experts": 1,
  "num_experts_per_tok": 6,
  "scoring_func": "sqrtsoftplus",
  "topk_method": "noaux_tc",
  "norm_topk_prob": true,
  "routed_scaling_factor": 1.5,
  "sliding_window": 128,
  "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
  "compress_rope_theta": 160000,
  "kv_source_layer_ids": [2, 8, 14, 20],
  "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
  "index_n_heads": 32,
  "index_head_dim": 128,
  "index_topk": 512,
  "candidate_source_layer_id": 20,
  "candidate_topk_blocks": 2048,
  "candidate_block_size": 8,
  "hc_mult": 4,
  "hc_sinkhorn_iters": 20,
  "hc_eps": 1e-06,
  "engram_layer_ids": [1, 14],
  "engram_num_embeddings": [384006168, 384016682],
  "engram_max_ngram_size": 4,
  "engram_vocab_size": 16000000,
  "engram_n_heads": 8,
  "engram_head_dim": 256,
  "engram_pad_token_id": 2,
  "engram_compressed_vocab_size": 99092,
  "num_nextn_predict_layers": 3,
  "dspark_block_size": 5,
  "dspark_noise_token_id": 128799,
  "dspark_target_layer_ids": [37, 38, 39],
  "dspark_markov_rank": 256,
  "dspark_n_routed_experts": 128,
  "dspark_num_experts_per_tok": 3
 },
 "vision_config": {
  "model_type": "deepseek_v41_vision",
  "num_hidden_layers": 32,
  "hidden_size": 1024,
  "num_attention_heads": 16,
  "intermediate_size": 2816,
  "patch_size": 14,
  "rope_theta": 10000,
  "downsample_ratio": 3,
  "max_image_tokens": 1024,
  "min_pixels": 295936,
  "max_wh_ratio": null
 }
})JSON";

inline std::string config_json(const std::string& patch_from = "", const std::string& patch_to = "") {
  std::string s = kConfig;
  if (!patch_from.empty()) {
    const size_t at = s.find(patch_from);
    if (at == std::string::npos) throw std::runtime_error("patch anchor missing: " + patch_from);
    s.replace(at, patch_from.size(), patch_to);
  }
  return s;
}

// The EXL3 trellis pack's config.json: the release's shape with the
// quantization contract replaced by quant_method exl3 / codebook mul1.
inline std::string exl3_config_json() {
  return config_json(
      "\"quantization_config\": {\n"
      "  \"quant_method\": \"fp8\",\n"
      "  \"activation_scheme\": \"dynamic\",\n"
      "  \"weight_block_size\": [32, 32],\n"
      "  \"scale_fmt\": \"ue8m0\",\n"
      "  \"expert_dtype\": \"fp4\"\n"
      " }",
      "\"quantization_config\": {\n"
      "  \"quant_method\": \"exl3\",\n"
      "  \"codebook\": \"mul1\"\n"
      " }");
}

// The 1017 EXL3 pack's v1 k-map (schema_version absent): routed 4 bits on
// layers 0-9 and 30-39, 3 bits on 10-29; every shared width 6; Engram at 6,
// attention 6, indexer wk 8, head 6 and mtp 6.
inline std::string exl3_kmap_v1() {
  std::string s =
      R"({"codebook": "mul1", "num_hidden_layers": 40, "routed": {)";
  for (int l = 0; l < 40; ++l) {
    if (l) s += ", ";
    const int bits = (l <= 9 || l >= 30) ? 4 : 3;
    s += "\"" + std::to_string(l) + "\": " + std::to_string(bits);
  }
  s += R"(}, "shared": {)";
  for (int l = 0; l < 40; ++l) {
    if (l) s += ", ";
    s += "\"" + std::to_string(l) + "\": 6";
  }
  s +=
      R"(}, "engram": {"1": 6, "14": 6}, "attn_default": 6, "indexer_wk_bits": 8, "head_bits": 6, "mtp_bits": 6})";
  return s;
}

// The 1214 pack's schema v2 k-map: routed 3 (layers 18-22: 2), shared 5 on
// 0-10/30-39 and 4 on 11-29, layer 29's shared_experts w1/w3 4-bit and w2
// 5-bit, attention 5 with layer 0 wq_a/wkv 6, Engram native F16, BF16 Engram
// q/k, native F16 indexer wk, head 6 and mtp 4. shared_overrides carries the
// pack's informational note.
inline std::string exl3_kmap_v2() {
  std::string s =
      R"({"schema_version": 2, "codebook": "mul1", "num_hidden_layers": 40, "routed": {)";
  for (int l = 0; l < 40; ++l) {
    if (l) s += ", ";
    const int bits = (l >= 18 && l <= 22) ? 2 : 3;
    s += "\"" + std::to_string(l) + "\": " + std::to_string(bits);
  }
  s += R"(}, "shared": {)";
  for (int l = 0; l < 40; ++l) {
    if (l) s += ", ";
    const int bits = (l >= 11 && l <= 29) ? 4 : 5;
    s += "\"" + std::to_string(l) + "\": " + std::to_string(bits);
  }
  s +=
      R"(}, "shared_experts": {"29": {"w1": 4, "w2": 5, "w3": 4}}, "shared_overrides": {"29": {"note": "w1/w3 4-bit, w2 5-bit"}}, "attn_default": 5, "attn": {"0": {"wq_a": 6, "wkv": 6}}, "engram": {"1": 16, "14": 16}, "engram_qk_dtype": "BF16", "engram_wkv_native": "f16", "indexer_wk_bits": 16, "indexer_wk_native": "f16", "head_bits": 6, "mtp_bits": 4})";
  return s;
}

}  // namespace dsv41_test
