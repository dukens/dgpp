#!/usr/bin/env python3
"""Build and verify the extended EXL3 width map for the 1214 pack.

The safetensors headers of
LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw (dtypes and shapes) are the
source of truth for the widths; config.json supplies the layer lists and the
pack's shipped exl3_k_map.json is checked field by field.  The output is the
fork's schema_version 2 map, which keeps the 1017-style scalar fields and adds
the per-matrix shared-expert and per-site attention refinements.

usage:
  tools/dsv41_1214_kmap.py -o dsv41_1214_k_map.json
  tools/dsv41_1214_kmap.py --cache-dir /tmp/libert-hf \
      --manifest /tmp/libert-kmap/quantization_config.json -o /tmp/k_map.json

Standard library only.  Headers are fetched with HTTP Range requests and
cached under --cache-dir.  The verification report goes to stderr; the
augmented map is written beside config.json by default (or to --output; "-"
means stdout).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_REPO = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
DEFAULT_REVISION = "main"
USER_AGENT = "dgpp-dsv41-kmap/1"
NATIVE_F16 = 16

# Model-card claims (README.md, "Tensor groups") such as MTP dense widths and
# the engram q/k dtype, checked against the headers below.
CARD_MTP_ROUTED_BITS = 4
CARD_MTP_DENSE_BITS = 6
CARD_ENGRAM_QK_DTYPE_CLAIM = "F32"
CARD_COMPRESSOR_WGATE_LAYERS = frozenset({2, 8, 14, 20})

DTYPE_SIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}
TORCH_DTYPE_TO_SAFETENSORS = {
    "torch.bool": "BOOL",
    "torch.uint8": "U8",
    "torch.int8": "I8",
    "torch.int16": "I16",
    "torch.int32": "I32",
    "torch.int64": "I64",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float32": "F32",
    "torch.float64": "F64",
}
EXL3_PARTS = (".trellis", ".suh", ".svh", ".mul1")
RX_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
RX_MTP = re.compile(r"^mtp\.(\d+)\.(.+)$")
RX_EXPERT = re.compile(r"^ffn\.experts\.(\d+)\.(w[123])$")
RX_WOA_SLICE = re.compile(r"^wo_a\.slice\.(\d+)$")

SCHEMA_DOC = """\
Extended EXL3 width map, schema_version 2.  A 1017-style map is accepted as
schema_version 1 (field absent).  Bits are EXL3 trellis widths, 1..8.  The
value 16 is the native-F16 sentinel (not a trellis); the optional *_native
markers state that explicitly.

{
  "schema_version": 2,
  "codebook": "mul1",
  "mul1_multiplier": <uint32>,             # optional (1017 schema)
  "mul1_marker_i32": <int32>,              # optional (1017 schema)
  "num_hidden_layers": <int>,              # must equal text_config.num_hidden_layers
  "routed": {"<layer>": <bits>},           # per-layer; w1 = w2 = w3
  "shared": {"<layer>": <bits>},           # per-layer default for w1/w2/w3
  "shared_experts": {                      # optional per-matrix refinement
    "<layer>": {"w1": <bits>, "w2": <bits>, "w3": <bits>}
  },
  "shared_overrides": {...},               # optional v1 field; notes ignored, numbers override shared
  "attn_default": <bits>,                  # default for all sites below
  "attn": {                                # optional per-site overrides
    "<layer>": {"wq_a": <bits>, "wq_b": <bits>, "wkv": <bits>,
                "wo_a": <bits>, "wo_b": <bits>,
                "compressor.wkv": <bits>, "compressor.wgate": <bits>,
                "indexer.wq_b": <bits>}
  },
  "engram": {"<layer>": <bits>},           # per Engram layer; 16 = native F16
  "engram_qk_dtype": "BF16",               # actual storage dtype of engram q_weight/k_weight
  "engram_wkv_native": "f16",              # marker when width 16 is native F16
  "indexer_wk_bits": <bits>,               # 16 = native F16
  "indexer_wk_native": "f16",              # marker when width 16 is native F16
  "head_bits": <bits>,
  "mtp_bits": <bits>                       # every matrix under mtp.S.
}

Resolution: shared(layer,w) = shared_experts[layer][w] if present, else
shared[layer]; attention(layer,site) = attn[layer][site] if present, else
attn_default; every matrix under mtp.S. takes mtp_bits.  For v1 input,
numeric shared_overrides still override shared[layer] and a non-numeric
entry is informational (the 1214 pack ships {"29": {"note": ...}}); width 16
in engram/indexer_wk is the native-F16 sentinel (the loader's existing
checked F16->F32->BF16 path handles both; the chains are BF16-exact).
"""


class KMapError(RuntimeError):
    pass


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.problems: list[str] = []

    def heading(self, title: str) -> None:
        self.lines.extend(["", f"== {title} =="])

    def info(self, text: str) -> None:
        self.lines.append(text)

    def check(self, ok: bool, label: str, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        self.lines.append(f"{'PASS' if ok else 'FAIL'} {label}{suffix}")
        if not ok:
            self.problems.append(label + suffix)

    def note(self, text: str) -> None:
        self.lines.append(f"NOTE {text}")

    def render(self) -> str:
        return "\n".join(self.lines)


def _short(issues: list[str], limit: int = 4) -> str:
    if not issues:
        return ""
    text = "; ".join(issues[:limit])
    return text + (f"; ... ({len(issues)} total)" if len(issues) > limit else "")


def layer_ranges(layers) -> str:
    values = sorted({int(layer) for layer in layers})
    if not values:
        return "none"
    parts = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def _choose_default(values: list[int]) -> int:
    counts = Counter(values)
    top = max(counts.values())
    candidates = sorted(v for v, count in counts.items() if count == top)
    return values[0] if values[0] in candidates else candidates[0]


class PackSource:
    """Cache-backed reader for the pack (resolve + safetensors Range reads)."""

    def __init__(self, repo, revision, cache_dir, pack_dir, refresh):
        self.repo = repo
        self.revision = revision
        self.cache_dir = cache_dir
        self.pack_dir = pack_dir
        self.refresh = refresh
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _url(self, filename: str) -> str:
        repo = urllib.parse.quote(self.repo, safe="/")
        revision = urllib.parse.quote(self.revision, safe="")
        return (
            f"https://huggingface.co/{repo}/resolve/{revision}/"
            f"{urllib.parse.quote(filename)}"
        )

    @staticmethod
    def _request(url, headers=None):
        merged = {"User-Agent": USER_AGENT}
        if headers:
            merged.update(headers)
        return urllib.request.Request(url, headers=merged)

    def _fetch_to(self, filename: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            request = self._request(self._url(filename))
            with urllib.request.urlopen(
                request, timeout=300
            ) as response, tmp.open("wb") as fh:
                shutil.copyfileobj(response, fh)
            tmp.replace(dest)
        finally:
            if tmp.exists():
                tmp.unlink()

    def _range(self, filename: str, start: int, end: int) -> bytes:
        request = self._request(
            self._url(filename), {"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            if response.status != 206:
                raise KMapError(
                    f"{filename}: HTTP {response.status} for range "
                    f"{start}-{end} (server ignored Range)"
                )
            data = response.read()
        if len(data) != end - start + 1:
            raise KMapError(
                f"{filename}: short range {start}-{end}: {len(data)} bytes"
            )
        return data

    def file(self, cache_name: str, *pack_names: str) -> Path:
        if self.pack_dir is not None:
            for name in pack_names:
                candidate = self.pack_dir / name
                if candidate.exists():
                    return candidate
        dest = self.cache_dir / cache_name
        if dest.exists() and not self.refresh:
            return dest
        self._fetch_to(pack_names[0], dest)
        return dest

    def header_info(self, shard: str) -> tuple[dict, int]:
        for root in (self.pack_dir, self.cache_dir):
            if root is None:
                continue
            path = root / shard
            if not path.exists():
                continue
            with path.open("rb") as fh:
                raw = fh.read(8)
                if len(raw) != 8:
                    raise KMapError(f"{path}: truncated safetensors prefix")
                header_len = struct.unpack("<Q", raw)[0]
                return json.loads(fh.read(header_len)), header_len
        cache = self.cache_dir / "headers" / f"{shard}.json"
        if cache.exists() and not self.refresh:
            record = json.loads(cache.read_text())
            if "header_len" in record and isinstance(
                record.get("header"), dict
            ):
                return record["header"], int(record["header_len"])
            header_len = struct.unpack("<Q", self._range(shard, 0, 7))[0]
            return record, header_len
        header_len = struct.unpack("<Q", self._range(shard, 0, 7))[0]
        if header_len <= 0 or header_len > 100_000_000:
            raise KMapError(f"{shard}: implausible safetensors header length")
        header = json.loads(self._range(shard, 8, 8 + header_len - 1))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"header_len": header_len, "header": header})
        )
        return header, header_len

    def scalar_i32(self, shard, header_len, header, tensor) -> int:
        info = header.get(tensor)
        if info is None or info.get("dtype") != "I32":
            raise KMapError(f"{tensor}: not an I32 tensor")
        lo, hi = (int(x) for x in info["data_offsets"])
        if hi - lo != 4:
            raise KMapError(f"{tensor}: not a 4-byte scalar")
        for root in (self.pack_dir, self.cache_dir):
            if root is None or not (root / shard).exists():
                continue
            with (root / shard).open("rb") as fh:
                fh.seek(8 + header_len + lo)
                data = fh.read(4)
            if len(data) != 4:
                raise KMapError(f"{tensor}: short local read")
            return struct.unpack("<i", data)[0]
        data = self._range(
            shard, 8 + header_len + lo, 8 + header_len + hi - 1
        )
        return struct.unpack("<i", data)[0]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "dsv41_1214_kmap"),
    )
    parser.add_argument(
        "--pack-dir",
        help="local pack directory (config.json, exl3_k_map.json, index, shards)",
    )
    parser.add_argument(
        "--manifest",
        help="local quantization_config.json; default: read/download from the pack",
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="skip quantization_config.json cross-checks",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output path, or - for stdout (default: exl3_k_map.json beside "
        "config.json in --pack-dir, else beside the cached config)",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args(argv)


def load_pack(args, source: PackSource) -> dict:
    config = json.loads(source.file("config.json", "config.json").read_text())
    shipped = json.loads(
        source.file("exl3_k_map.json", "exl3_k_map.json").read_text()
    )
    index = json.loads(
        source.file(
            "index.json", "model.safetensors.index.json", "index.json"
        ).read_text()
    )
    manifest_path = None
    if not args.no_manifest:
        if args.manifest:
            manifest_path = Path(args.manifest).expanduser()
            if not manifest_path.is_file():
                raise KMapError(f"manifest not found: {manifest_path}")
        else:
            manifest_path = source.file(
                "quantization_config.json", "quantization_config.json"
            )
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path else None
    )
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise KMapError("model.safetensors.index.json has no weight_map")
    shards = sorted(set(weight_map.values()))
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        fetched = list(pool.map(source.header_info, shards))
    headers = dict(zip(shards, fetched, strict=True))
    tensor_meta = {
        name: (info["dtype"], info["shape"], shard)
        for shard, (header, _header_len) in headers.items()
        for name, info in header.items()
        if name != "__metadata__"
    }
    return {
        "config": config,
        "shipped": shipped,
        "index": index,
        "headers": headers,
        "tensor_meta": tensor_meta,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "shards": shards,
    }


def split_exl3(tensor_meta: dict, report: Report):
    modules = {
        name[: -len(".trellis")]
        for name in tensor_meta
        if name.endswith(".trellis")
    }
    partner_modules = {
        name[: -len(suffix)]
        for suffix in (".suh", ".svh", ".mul1")
        for name in tensor_meta
        if name.endswith(suffix)
    }
    issues = [
        f"{mod}: orphan partner" for mod in sorted(partner_modules - modules)
    ]
    exl3_bits: dict[str, int] = {}
    for mod in sorted(modules):
        parts = {
            suffix: tensor_meta.get(mod + suffix) for suffix in EXL3_PARTS
        }
        if any(part is None for part in parts.values()):
            issues.append(f"{mod}: missing partner")
            continue
        tre, suh, svh, mul = (
            parts[".trellis"],
            parts[".suh"],
            parts[".svh"],
            parts[".mul1"],
        )
        if tre[0] != "I16" or suh[0] != "F16" or svh[0] != "F16":
            issues.append(f"{mod}: trellis/suh/svh dtype")
        if mul[0] != "I32" or list(mul[1]) != []:
            issues.append(f"{mod}: mul1 is not an I32 scalar")
        shape = tre[1]
        if len(shape) != 3 or int(shape[2]) % 16:
            issues.append(f"{mod}: trellis shape {shape}")
            continue
        kt, nt, bits = int(shape[0]), int(shape[1]), int(shape[2]) // 16
        if not 1 <= bits <= 8:
            issues.append(f"{mod}: bits {bits}")
        if kt % 8 or nt % 8:
            issues.append(f"{mod}: K/N not multiples of 128")
        if list(suh[1]) != [kt * 16] or list(svh[1]) != [nt * 16]:
            issues.append(f"{mod}: suh/svh shapes")
        exl3_bits[mod] = bits
    report.check(
        not issues,
        f"EXL3 structure: {len(modules)} matrices, four tensors, "
        "I16/F16/F16/I32, K/N multiple of 128, mul1 scalar",
        _short(issues),
    )
    exl3_names = {
        mod + suffix for mod in modules for suffix in EXL3_PARTS
    }
    native = {
        name: (meta[0], meta[1])
        for name, meta in tensor_meta.items()
        if name not in exl3_names
    }
    return exl3_bits, native


def derive(exl3_bits: dict[str, int], native: dict, config: dict, report: Report):
    tc = config.get("text_config", config)
    n_layers = int(tc["num_hidden_layers"])
    n_nextn = int(tc.get("num_nextn_predict_layers", 0))
    n_routed = int(tc["n_routed_experts"])
    n_dspark = int(tc["dspark_n_routed_experts"])
    kv_sources = {int(x) for x in tc.get("kv_source_layer_ids", [])}
    idx_sources = {int(x) for x in tc.get("index_source_layer_ids", [])}
    engram_layers = [int(x) for x in tc.get("engram_layer_ids", [])]
    compress_ratios = [int(x) for x in tc.get("compress_ratios", [])]

    routed_entries = defaultdict(list)
    shared_entries = defaultdict(list)
    attn_sites: dict[tuple[int, str], int] = {}
    wo_a_slices = defaultdict(dict)
    engram_exl3: dict[int, int] = {}
    indexer_wk_exl3: dict[int, int] = {}
    mtp_modules = defaultdict(list)
    unexpected: list[str] = []
    head_bits = exl3_bits.get("head")
    for mod, bits in exl3_bits.items():
        if mod == "head":
            continue
        layer_match = RX_LAYER.match(mod)
        if layer_match:
            layer = int(layer_match.group(1))
            rest = layer_match.group(2)
            if layer >= n_layers:
                unexpected.append(mod)
            elif RX_EXPERT.match(rest):
                expert_match = RX_EXPERT.match(rest)
                routed_entries[layer].append(
                    (int(expert_match.group(1)), expert_match.group(2), bits)
                )
            elif rest.startswith("ffn.experts."):
                unexpected.append(mod)
            elif rest.startswith("ffn.shared_experts."):
                weight = rest[len("ffn.shared_experts.") :]
                if weight in ("w1", "w2", "w3"):
                    shared_entries[layer].append((weight, bits))
                else:
                    unexpected.append(mod)
            elif rest == "engram.wkv":
                engram_exl3[layer] = bits
            elif rest.startswith("engram."):
                unexpected.append(mod)
            elif rest.startswith("attn."):
                suffix = rest[len("attn.") :]
                if suffix in (
                    "wq_a",
                    "wq_b",
                    "wkv",
                    "wo_b",
                    "compressor.wkv",
                    "compressor.wgate",
                    "indexer.wq_b",
                ):
                    attn_sites[(layer, suffix)] = bits
                elif suffix == "indexer.wk":
                    indexer_wk_exl3[layer] = bits
                elif RX_WOA_SLICE.match(suffix):
                    wo_a_slices[layer][
                        int(RX_WOA_SLICE.match(suffix).group(1))
                    ] = bits
                else:
                    unexpected.append(mod)
            else:
                unexpected.append(mod)
            continue
        mtp_match = RX_MTP.match(mod)
        if mtp_match:
            mtp_modules[int(mtp_match.group(1))].append(
                (mtp_match.group(2), bits)
            )
        else:
            unexpected.append(mod)
    report.check(
        not unexpected,
        "all EXL3 matrices are layer, head or mtp modules",
        _short(unexpected),
    )

    routed: dict[int, int] = {}
    routed_issues = []
    for layer in range(n_layers):
        entries = routed_entries.get(layer, [])
        if len(entries) != n_routed * 3:
            routed_issues.append(
                f"layer {layer}: {len(entries)} != {n_routed * 3}"
            )
            continue
        for weight in ("w1", "w2", "w3"):
            experts = {e for e, w, _ in entries if w == weight}
            if experts != set(range(n_routed)):
                routed_issues.append(f"layer {layer} {weight}: expert set")
        widths = {bits for _, _, bits in entries}
        if len(widths) != 1:
            routed_issues.append(f"layer {layer}: widths {sorted(widths)}")
        else:
            routed[layer] = next(iter(widths))
    report.check(
        not routed_issues,
        f"routed experts: {n_layers} layers x {n_routed} experts x w1/w2/w3, "
        "one width per layer",
        _short(routed_issues),
    )

    shared: dict[int, dict[str, int]] = {}
    shared_issues = []
    for layer in range(n_layers):
        by_weight = defaultdict(list)
        for weight, bits in shared_entries.get(layer, []):
            by_weight[weight].append(bits)
        if set(by_weight) != {"w1", "w2", "w3"} or any(
            len(v) != 1 for v in by_weight.values()
        ):
            shared_issues.append(f"layer {layer}: {sorted(by_weight)}")
            continue
        shared[layer] = {
            weight: by_weight[weight][0] for weight in ("w1", "w2", "w3")
        }
    report.check(
        not shared_issues,
        f"shared experts: {n_layers} layers x w1/w2/w3",
        _short(shared_issues),
    )

    wo_issues = []
    for layer, slices in sorted(wo_a_slices.items()):
        if set(slices) != set(range(8)) or len(set(slices.values())) != 1:
            wo_issues.append(f"layer {layer}: slices {sorted(slices)}")
        if slices:
            attn_sites[(layer, "wo_a")] = next(iter(slices.values()))
    report.check(
        not wo_issues,
        "attention wo_a: eight slices per layer, one width",
        _short(wo_issues),
    )
    missing_core = [
        f"{layer}:{site}"
        for layer in range(n_layers)
        for site in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
        if (layer, site) not in attn_sites
    ]
    report.check(
        not missing_core,
        "attention core sites on every backbone layer",
        _short(missing_core),
    )

    def site_layers(site):
        return {layer for (layer, name) in attn_sites if name == site}

    actual_wkv = site_layers("compressor.wkv")
    actual_wgate = site_layers("compressor.wgate")
    actual_indexer = site_layers("indexer.wq_b")
    report.check(
        actual_wkv == kv_sources,
        "compressor.wkv layers match kv_source_layer_ids",
        f"actual {layer_ranges(actual_wkv)}",
    )
    wgate_expected = {
        layer
        for layer in kv_sources
        if 0 <= layer < len(compress_ratios)
        and compress_ratios[layer] > 1
    }
    report.check(
        actual_wgate == wgate_expected,
        "compressor.wgate covers kv sources with compress_ratio > 1",
        f"actual {layer_ranges(actual_wgate)}",
    )
    report.check(
        actual_indexer == idx_sources,
        "indexer.wq_b layers match index_source_layer_ids",
        f"actual {layer_ranges(actual_indexer)}",
    )

    indexer_wk_native = {}
    engram_native = {}
    engram_qk = {}
    for name, (dtype, shape) in native.items():
        layer_match = RX_LAYER.match(name)
        if not layer_match:
            continue
        layer = int(layer_match.group(1))
        rest = layer_match.group(2)
        if rest == "attn.indexer.wk.weight":
            indexer_wk_native[layer] = (dtype, shape)
        elif rest == "engram.wkv.weight":
            engram_native[layer] = (dtype, shape)
        elif rest in ("engram.q_weight", "engram.k_weight"):
            engram_qk[(layer, rest)] = (dtype, shape)
    report.check(
        not [name for name in native if ".engram.embed." in name],
        "Engram n-gram tables absent from the pack (base snapshot supplies them)",
        "",
    )
    report.check(
        len(engram_qk) == 2 * len(engram_layers),
        "engram q_weight and k_weight on every Engram layer",
        f"{len(engram_qk)} tensors",
    )
    qk_dtypes = Counter(dtype for dtype, _shape in engram_qk.values())
    report.check(
        len(qk_dtypes) == 1,
        "engram q_weight/k_weight have one storage dtype",
        f"{dict(sorted(qk_dtypes.items()))}",
    )
    qk_dtype = next(iter(qk_dtypes)) if len(qk_dtypes) == 1 else None

    wk_issues = []
    wk_widths: dict[int, int] = {}
    for layer, (dtype, _shape) in indexer_wk_native.items():
        if dtype != "F16":
            wk_issues.append(f"layer {layer}: native dtype {dtype}")
        wk_widths[layer] = NATIVE_F16
    for layer, bits in indexer_wk_exl3.items():
        if layer in wk_widths:
            wk_issues.append(f"layer {layer}: native and EXL3")
        wk_widths[layer] = bits
    report.check(
        not wk_issues and len(set(wk_widths.values())) == 1,
        "indexer.wk is one native-F16 or EXL3 width across its layers",
        f"widths {sorted(set(wk_widths.values()))}",
    )
    report.check(
        set(wk_widths) == kv_sources,
        "indexer.wk layers match kv_source_layer_ids",
        f"actual {layer_ranges(set(wk_widths))}",
    )
    indexer_wk_bits = (
        next(iter(set(wk_widths.values()))) if wk_widths else 0
    )
    indexer_wk_marker = (
        "f16"
        if indexer_wk_bits == NATIVE_F16
        and indexer_wk_native
        and not indexer_wk_exl3
        and all(dtype == "F16" for dtype, _ in indexer_wk_native.values())
        else None
    )

    engram_issues = []
    engram_widths = {}
    for layer in engram_layers:
        if layer in engram_exl3:
            engram_widths[layer] = engram_exl3[layer]
        elif layer in engram_native:
            dtype, _shape = engram_native[layer]
            if dtype != "F16":
                engram_issues.append(f"layer {layer}: native dtype {dtype}")
            engram_widths[layer] = NATIVE_F16
        else:
            engram_issues.append(f"layer {layer}: missing engram.wkv")
    extra_engram = (set(engram_exl3) | set(engram_native)) - set(
        engram_layers
    )
    if extra_engram:
        engram_issues.append(f"extra on {layer_ranges(extra_engram)}")
    report.check(
        not engram_issues,
        "engram.wkv on every Engram layer, native F16 or trellis",
        _short(engram_issues),
    )
    engram_marker = (
        "f16"
        if engram_native
        and not engram_exl3
        and all(dtype == "F16" for dtype, _ in engram_native.values())
        and all(bits == NATIVE_F16 for bits in engram_widths.values())
        else None
    )

    report.check(
        head_bits is not None,
        "head is an EXL3 matrix",
        f"bits {head_bits}",
    )
    mtp_stages = sorted(mtp_modules)
    report.check(
        set(mtp_stages) == set(range(n_nextn)),
        "MTP stages match num_nextn_predict_layers",
        f"stages {mtp_stages}",
    )
    mtp_bits_values = {bits for entries in mtp_modules.values() for _, bits in entries}
    mtp_issues = []
    mtp_routed_bits = set()
    mtp_dense_bits = set()
    mtp_experts = defaultdict(lambda: defaultdict(set))
    mtp_attention = defaultdict(set)
    mtp_main_proj_stages = []
    for stage in mtp_stages:
        for rest, bits in mtp_modules[stage]:
            mtp_bits_values.add(bits)
            expert_match = RX_EXPERT.match(rest)
            if expert_match:
                mtp_experts[stage][expert_match.group(2)].add(
                    int(expert_match.group(1))
                )
                mtp_routed_bits.add(bits)
            elif rest == "main_proj":
                mtp_main_proj_stages.append(stage)
                mtp_dense_bits.add(bits)
            elif rest.startswith("ffn.shared_experts."):
                if rest[len("ffn.shared_experts.") :] in ("w1", "w2", "w3"):
                    mtp_dense_bits.add(bits)
                else:
                    mtp_issues.append(f"stage {stage}: {rest}")
            elif rest.startswith("attn."):
                suffix = rest[len("attn.") :]
                if suffix in ("wq_a", "wq_b", "wkv", "wo_b") or (
                    RX_WOA_SLICE.match(suffix)
                ):
                    mtp_attention[stage].add(suffix)
                    mtp_dense_bits.add(bits)
                else:
                    mtp_issues.append(f"stage {stage}: {rest}")
            else:
                mtp_issues.append(f"stage {stage}: {rest}")
    for stage in mtp_stages:
        for weight in ("w1", "w2", "w3"):
            if mtp_experts[stage][weight] != set(range(n_dspark)):
                mtp_issues.append(f"stage {stage} {weight}: expert set")
        expected_attention = {
            "wq_a",
            "wq_b",
            "wkv",
            "wo_b",
        } | {f"wo_a.slice.{i}" for i in range(8)}
        if mtp_attention[stage] != expected_attention:
            mtp_issues.append(f"stage {stage}: attention sites")
    report.check(
        not mtp_issues,
        f"MTP: {sum(len(v) for v in mtp_modules.values())} EXL3 matrices in "
        f"{len(mtp_stages)} stages",
        _short(mtp_issues),
    )
    report.check(
        len(mtp_bits_values) == 1,
        "every MTP EXL3 matrix has one width (mtp_bits)",
        f"widths {sorted(mtp_bits_values)}",
    )
    report.check(
        mtp_main_proj_stages == [0],
        "mtp.0.main_proj is present only on stage 0",
        f"stages {mtp_main_proj_stages}",
    )
    mtp_bits = (
        next(iter(mtp_bits_values)) if len(mtp_bits_values) == 1 else 0
    )

    attn_counts = Counter(attn_sites.values())
    attn_default = (
        min(attn_counts, key=lambda bits: (-attn_counts[bits], bits))
        if attn_counts
        else 0
    )
    attn_overrides = defaultdict(dict)
    for (layer, site), bits in sorted(attn_sites.items()):
        if bits != attn_default:
            attn_overrides[layer][site] = bits
    matrix_count = sum(
        8 if site == "wo_a" else 1 for (_layer, site) in attn_sites
    )
    exception_count = sum(
        8 if site == "wo_a" else 1
        for (_layer, site), bits in attn_sites.items()
        if bits != attn_default
    )
    report.info(
        f"attention: {matrix_count} matrices, default {attn_default} on "
        f"{matrix_count - exception_count}; overrides "
        + (", ".join(
            f"layer {layer}: "
            + "/".join(f"{site}={bits}" for site, bits in sorted(sites.items()))
            for layer, sites in sorted(attn_overrides.items())
        ) or "none")
    )

    shared_scalar = {}
    shared_mixed = {}
    for layer, widths in shared.items():
        ordered = [widths["w1"], widths["w2"], widths["w3"]]
        shared_scalar[layer] = _choose_default(ordered)
        if len(set(ordered)) != 1:
            shared_mixed[layer] = widths

    extended = {
        "schema_version": 2,
        "codebook": "mul1",
        "routed": {str(layer): routed[layer] for layer in sorted(routed)},
        "shared": {
            str(layer): shared_scalar[layer] for layer in sorted(shared_scalar)
        },
        "shared_experts": {
            str(layer): dict(widths) for layer, widths in sorted(shared_mixed.items())
        },
        "attn_default": attn_default,
        "attn": {
            str(layer): {site: bits for site, bits in sorted(sites.items())}
            for layer, sites in sorted(attn_overrides.items())
        },
        "engram": {
            str(layer): engram_widths[layer]
            for layer in engram_layers
            if layer in engram_widths
        },
        "indexer_wk_bits": indexer_wk_bits,
        "head_bits": head_bits if head_bits is not None else 0,
        "mtp_bits": mtp_bits,
        "num_hidden_layers": n_layers,
    }
    if qk_dtype:
        extended["engram_qk_dtype"] = qk_dtype
    if engram_marker:
        extended["engram_wkv_native"] = engram_marker
    if indexer_wk_marker:
        extended["indexer_wk_native"] = indexer_wk_marker

    reconstruction_issues = [
        f"{mod}: header {bits} vs map {_expected_bits(extended, mod)}"
        for mod, bits in exl3_bits.items()
        if _expected_bits(extended, mod) != bits
    ]
    report.check(
        not reconstruction_issues,
        "extended map reproduces every EXL3 matrix width",
        _short(reconstruction_issues),
    )

    report.heading("derived width classes")
    routed_groups = defaultdict(list)
    for layer, bits in routed.items():
        routed_groups[bits].append(layer)
    report.info(
        "routed (w1=w2=w3): "
        + ", ".join(
            f"{bits}@{layer_ranges(layers)}"
            for bits, layers in sorted(routed_groups.items())
        )
    )
    shared_groups = defaultdict(list)
    for layer, widths in shared.items():
        shared_groups[
            (widths["w1"], widths["w2"], widths["w3"])
        ].append(layer)
    report.info(
        "shared (w1/w2/w3): "
        + ", ".join(
            f"{w1}/{w2}/{w3}@{layer_ranges(layers)}"
            for (w1, w2, w3), layers in sorted(shared_groups.items())
        )
    )
    site_groups = defaultdict(lambda: defaultdict(list))
    for (layer, site), bits in attn_sites.items():
        site_groups[site][bits].append(layer)
    for site in sorted(site_groups):
        report.info(
            f"attention {site}: "
            + ", ".join(
                f"{bits}@{layer_ranges(layers)}"
                for bits, layers in sorted(site_groups[site].items())
            )
        )
    report.info(
        "indexer.wk: "
        + ", ".join(
            f"{bits}@{layer_ranges(layers)}"
            for bits, layers in _group_ints(wk_widths).items()
        )
        + (f" (native {indexer_wk_marker})" if indexer_wk_marker else "")
    )
    report.info(
        "engram.wkv: "
        + ", ".join(
            f"{bits}@{layer_ranges(layers)}"
            for bits, layers in _group_ints(engram_widths).items()
        )
        + (f" (native {engram_marker})" if engram_marker else "")
    )
    report.info(f"head: {head_bits}; mtp: {mtp_bits}")
    report.info(
        "engram q_weight/k_weight: "
        + ", ".join(
            f"{dtype}={count}" for dtype, count in sorted(qk_dtypes.items())
        )
        + "; shapes "
        + ", ".join(
            str(list(shape))
            for shape in sorted({tuple(shape) for _dtype, shape in engram_qk.values()})
        )
        if engram_qk
        else "engram q_weight/k_weight: none"
    )
    report.info(
        "native tensors: "
        + ", ".join(
            f"{dtype}={count}"
            for dtype, count in sorted(
                Counter(dtype for dtype, _shape in native.values()).items()
            )
        )
    )

    facts = {
        "n_layers": n_layers,
        "n_nextn": n_nextn,
        "engram_layers": engram_layers,
        "routed": routed,
        "shared": shared,
        "shared_scalar": shared_scalar,
        "shared_mixed": shared_mixed,
        "attn_default": attn_default,
        "attn_overrides": attn_overrides,
        "engram_widths": engram_widths,
        "engram_marker": engram_marker,
        "indexer_wk_bits": indexer_wk_bits,
        "indexer_wk_marker": indexer_wk_marker,
        "head_bits": head_bits,
        "mtp_bits": mtp_bits,
        "mtp_routed_bits": mtp_routed_bits,
        "mtp_dense_bits": mtp_dense_bits,
        "mtp_stages": mtp_stages,
        "actual_wgate": actual_wgate,
        "qk_dtypes": qk_dtypes,
        "qk_dtype": qk_dtype,
        "exl3_bits": exl3_bits,
        "extended": extended,
    }
    return facts


def _group_ints(widths: dict[int, int]):
    grouped = defaultdict(list)
    for layer, bits in widths.items():
        grouped[bits].append(layer)
    return dict(sorted(grouped.items()))


def _expected_bits(extended: dict, module: str) -> int:
    if module == "head":
        return int(extended["head_bits"])
    if module.startswith("mtp."):
        return int(extended["mtp_bits"])
    layer_match = RX_LAYER.match(module)
    if not layer_match:
        return -1
    layer = int(layer_match.group(1))
    rest = layer_match.group(2)
    if RX_EXPERT.match(rest):
        return int(extended["routed"][str(layer)])
    if rest.startswith("ffn.shared_experts."):
        weight = rest[len("ffn.shared_experts.") :]
        overrides = extended["shared_experts"].get(str(layer))
        if overrides and weight in overrides:
            return int(overrides[weight])
        return int(extended["shared"][str(layer)])
    if rest == "engram.wkv":
        return int(extended["engram"][str(layer)])
    if rest.startswith("attn."):
        suffix = rest[len("attn.") :]
        site = "wo_a" if RX_WOA_SLICE.match(suffix) else suffix
        if site == "indexer.wk":
            return int(extended["indexer_wk_bits"])
        return int(
            extended["attn"]
            .get(str(layer), {})
            .get(site, extended["attn_default"])
        )
    return -1


def verify_shipped(shipped, facts, manifest, marker_samples, report):
    report.heading("shipped exl3_k_map.json verification")
    required_keys = {
        "codebook",
        "mul1_multiplier",
        "mul1_marker_i32",
        "routed",
        "shared",
        "engram",
        "mtp_bits",
        "head_bits",
        "attn_default",
        "indexer_wk_bits",
        "num_hidden_layers",
    }
    missing_keys = sorted(required_keys - set(shipped))
    extra_keys = sorted(set(shipped) - required_keys - {"shared_overrides"})
    report.check(
        not missing_keys,
        "map has all required 1017-style scalar/list fields",
        f"missing {missing_keys}; extended input fields {extra_keys}",
    )
    report.check(
        shipped.get("codebook") == "mul1",
        "codebook is mul1",
        str(shipped.get("codebook")),
    )
    report.check(
        shipped.get("num_hidden_layers") == facts["n_layers"],
        "num_hidden_layers matches text_config",
        str(shipped.get("num_hidden_layers")),
    )
    shipped_routed = {
        int(layer): int(bits)
        for layer, bits in shipped.get("routed", {}).items()
    }
    report.check(
        shipped_routed == facts["routed"],
        "routed widths match all layers",
        f"mismatches {len(set(shipped_routed.items()) ^ set(facts['routed'].items()))}",
    )
    shipped_shared = {
        int(layer): int(bits)
        for layer, bits in shipped.get("shared", {}).items()
    }
    report.check(
        shipped_shared == facts["shared_scalar"],
        "shared scalar widths match all layers",
        "",
    )
    if facts["shared_mixed"]:
        report.note(
            "shipped shared scalar cannot express per-matrix widths: "
            + ", ".join(
                f"layer {layer}: "
                f"{widths['w1']}/{widths['w2']}/{widths['w3']}"
                for layer, widths in sorted(facts["shared_mixed"].items())
            )
            + "; encoded in shared_experts"
        )
    for key, value in sorted(
        shipped.get("shared_overrides", {}).items(), key=lambda item: str(item[0])
    ):
        layer = int(key)
        if isinstance(value, dict):
            report.note(
                f"shared_overrides[{layer}] is an informational object "
                f"({value}); a numeric parser must ignore it"
            )
            report.check(
                layer in facts["shared_mixed"],
                "shared_overrides note names a mixed layer",
                f"layer {layer}",
            )
        else:
            report.check(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and int(value) == facts["shared_scalar"].get(layer)
                and layer not in facts["shared_mixed"],
                "numeric shared_override matches the scalar layer width",
                f"layer {layer}",
            )
    shipped_engram = {
        int(layer): int(bits)
        for layer, bits in shipped.get("engram", {}).items()
    }
    report.check(
        shipped_engram == facts["engram_widths"],
        "engram widths match every Engram layer",
        f"shipped {shipped_engram}",
    )
    report.check(
        shipped.get("attn_default") == facts["attn_default"],
        "attn_default matches attention widths",
        str(shipped.get("attn_default")),
    )
    report.check(
        shipped.get("indexer_wk_bits") == facts["indexer_wk_bits"],
        "indexer_wk_bits matches indexer.wk",
        str(shipped.get("indexer_wk_bits")),
    )
    report.check(
        shipped.get("head_bits") == facts["head_bits"],
        "head_bits matches head",
        str(shipped.get("head_bits")),
    )
    report.check(
        shipped.get("mtp_bits") == facts["mtp_bits"],
        "mtp_bits matches every MTP matrix",
        str(shipped.get("mtp_bits")),
    )
    if marker_samples:
        values = set(marker_samples.values())
        report.check(
            len(values) == 1,
            "sampled mul1 markers agree",
            f"{len(marker_samples)} samples: {sorted(values)}",
        )
        marker = next(iter(values))
        report.check(
            shipped.get("mul1_marker_i32") == marker
            and (int(shipped.get("mul1_multiplier", 0)) & 0xFFFFFFFF)
            == (marker & 0xFFFFFFFF),
            "mul1_marker_i32 / mul1_multiplier match real mul1 tensors",
            f"shipped {shipped.get('mul1_marker_i32')}/"
            f"{shipped.get('mul1_multiplier')}",
        )
    if manifest is not None:
        multipliers = {
            entry.get("mul1_multiplier")
            for entry in manifest.get("tensor_storage", {}).values()
            if entry.get("quant_format") == "exl3"
        }
        report.check(
            multipliers == {shipped.get("mul1_multiplier")},
            "manifest mul1_multiplier matches the shipped map",
            f"manifest {sorted(multipliers, key=str)}",
        )
    if facts["attn_overrides"]:
        report.note(
            "shipped attn_default cannot express per-site overrides: "
            + ", ".join(
                f"layer {layer}: "
                + "/".join(
                    f"{site}={bits}" for site, bits in sorted(sites.items())
                )
                for layer, sites in sorted(facts["attn_overrides"].items())
            )
            + "; encoded in attn"
        )

    report.heading("pack-card claims vs headers")
    claims = [
        (
            "MTP routed experts 4 bpw",
            sorted(facts["mtp_routed_bits"]),
            facts["mtp_routed_bits"] == {CARD_MTP_ROUTED_BITS},
        ),
        (
            "MTP dense (attention, shared, main_proj) 6 bpw",
            sorted(facts["mtp_dense_bits"]),
            facts["mtp_dense_bits"] == {CARD_MTP_DENSE_BITS},
        ),
        (
            "engram q_weight/k_weight FP32",
            dict(sorted(facts["qk_dtypes"].items())),
            set(facts["qk_dtypes"]) == {CARD_ENGRAM_QK_DTYPE_CLAIM},
        ),
        (
            "compressor.wgate on layers 2,8,14,20",
            layer_ranges(facts["actual_wgate"]),
            facts["actual_wgate"] == set(CARD_COMPRESSOR_WGATE_LAYERS),
        ),
        (
            "indexer.wk and engram.wkv unquantized FP16",
            f"{facts['indexer_wk_marker']}/{facts['engram_marker']}",
            facts["indexer_wk_marker"] == "f16"
            and facts["engram_marker"] == "f16",
        ),
        (
            "head EXL3 6 bpw",
            str(facts["head_bits"]),
            facts["head_bits"] == 6,
        ),
    ]
    for claim, actual, match in claims:
        report.info(
            f"{'MATCH' if match else 'MISMATCH'} card: {claim} "
            f"-> headers: {actual}"
        )


def verify_manifest(manifest, tensor_meta, exl3_bits, shipped, config, report):
    report.heading("quantization_config.json manifest verification")
    storage = manifest.get("tensor_storage")
    if not isinstance(storage, dict):
        report.check(False, "manifest has tensor_storage", "")
        return
    manifest_tensors = {
        tensor: info
        for entry in storage.values()
        for tensor, info in entry.get("stored_tensors", {}).items()
    }
    mismatches = []
    for tensor, info in manifest_tensors.items():
        dtype = TORCH_DTYPE_TO_SAFETENSORS.get(info.get("dtype"))
        header = tensor_meta.get(tensor)
        if (
            dtype is None
            or header is None
            or header[0] != dtype
            or list(header[1]) != list(info["shape"])
        ):
            mismatches.append(tensor)
    report.check(
        not mismatches,
        f"manifest stored tensors match headers ({len(manifest_tensors)})",
        _short(mismatches),
    )
    manifest_exl3 = {
        module
        for module, entry in storage.items()
        if entry.get("quant_format") == "exl3"
    }
    non_mtp_exl3 = {
        module for module in exl3_bits if not module.startswith("mtp.")
    }
    report.check(
        manifest_exl3 == non_mtp_exl3,
        "manifest EXL3 modules are exactly the non-MTP EXL3 modules",
        f"manifest {len(manifest_exl3)}, headers {len(non_mtp_exl3)}",
    )
    bit_mismatches = [
        module
        for module in manifest_exl3
        if storage[module].get("bits_per_weight") != exl3_bits.get(module)
    ]
    report.check(
        not bit_mismatches,
        "manifest bits_per_weight matches every header trellis",
        _short(bit_mismatches),
    )
    report.check(
        not any(module.startswith("mtp.") for module in storage),
        "manifest contains no MTP groups",
        "as shipped",
    )
    missing = set(tensor_meta) - set(manifest_tensors)
    categories = Counter()
    other_missing = []
    for name in missing:
        if name.startswith("mtp."):
            category = "mtp"
        elif name.startswith("vision."):
            category = "vision"
        elif name.startswith("aligner."):
            category = "aligner"
        elif name.startswith("image_"):
            category = "image_*"
        elif name.endswith(".attn_sink"):
            category = "attn_sink"
        elif ".hc_attn_" in name or ".hc_ffn_" in name:
            category = "hc_*"
        else:
            category = "OTHER"
            other_missing.append(name)
        categories[category] += 1
    report.check(
        not other_missing,
        "every tensor the manifest omits is a known non-quantized group",
        _short(other_missing),
    )
    report.info(
        f"manifest: {len(manifest_tensors)} tensors / {len(storage)} modules; "
        f"headers: {len(tensor_meta)} tensors; omitted {len(missing)}: "
        + ", ".join(
            f"{name}={count}" for name, count in sorted(categories.items())
        )
    )
    quant = config.get("quantization_config", {})
    report.check(
        manifest.get("quant_method") == "exl3"
        and quant.get("quant_method") == "exl3"
        and manifest.get("codebook") == "mul1"
        and manifest.get("head_bits") == shipped.get("head_bits")
        and manifest.get("mtp_bits") == shipped.get("mtp_bits")
        and manifest.get("version") == quant.get("version")
        and manifest.get("bits") == quant.get("avg_bits"),
        "manifest top-level fields match config and shipped k-map",
        f"version={manifest.get('version')}, bits={manifest.get('bits')}, "
        f"head_bits={manifest.get('head_bits')}, "
        f"mtp_bits={manifest.get('mtp_bits')}, codebook={manifest.get('codebook')}",
    )


def read_markers(source, headers, weight_map, modules, report):
    samples = {}
    for module in modules:
        tensor = module + ".mul1"
        shard = weight_map.get(tensor)
        if shard is None:
            report.check(False, f"mul1 tensor present: {tensor}", "")
            continue
        header, header_len = headers[shard]
        try:
            samples[module] = source.scalar_i32(
                shard, header_len, header, tensor
            )
        except (KMapError, OSError, struct.error) as exc:
            report.check(False, f"read mul1 marker {tensor}", str(exc))
    report.check(
        len(samples) == len(modules),
        "sampled mul1 markers are readable",
        f"{len(samples)}/{len(modules)}",
    )
    report.heading("mul1 marker samples")
    for module in modules:
        if module in samples:
            report.info(f"  {module}.mul1 = {samples[module]}")
    return samples


def main(argv=None) -> int:
    args = parse_args(argv)
    report = Report()
    if args.output == "-":
        output_path = None
    elif args.output:
        output_path = Path(args.output).expanduser()
    else:
        output_base = (
            Path(args.pack_dir).expanduser()
            if args.pack_dir
            else Path(args.cache_dir).expanduser()
        )
        output_path = output_base / "exl3_k_map.json"
    source = PackSource(
        repo=args.repo,
        revision=args.revision,
        cache_dir=Path(args.cache_dir).expanduser(),
        pack_dir=Path(args.pack_dir).expanduser() if args.pack_dir else None,
        refresh=args.refresh,
    )
    try:
        pack = load_pack(args, source)
        report.heading("source")
        report.info(f"repo: {args.repo} @ {args.revision}")
        report.info(
            "manifest: "
            + (
                str(pack["manifest_path"])
                if pack["manifest_path"]
                else "skipped"
            )
        )
        report.heading("tensor census")
        tensor_meta = pack["tensor_meta"]
        weight_map = pack["index"]["weight_map"]
        report.check(
            set(tensor_meta) == set(weight_map),
            "headers and model.safetensors.index.json list the same tensors",
            f"headers {len(tensor_meta)}, index {len(weight_map)}",
        )
        report.check(
            all(
                tensor_meta[name][2] == weight_map[name]
                for name in tensor_meta
            ),
            "every tensor is in the shard the index names",
            "",
        )
        total_bytes = sum(
            math.prod(shape) * DTYPE_SIZE[dtype]
            for dtype, shape, _shard in tensor_meta.values()
        )
        report.check(
            pack["index"].get("metadata", {}).get("total_size") == total_bytes,
            "tensor bytes match index metadata.total_size",
            f"{total_bytes} bytes across {len(pack['shards'])} shards",
        )
        exl3_bits, native = split_exl3(tensor_meta, report)
        report.info(
            f"EXL3 matrices: {len(exl3_bits)}; native tensors: {len(native)}"
        )
        facts = derive(
            exl3_bits, native, pack["config"], report
        )
        marker_samples = read_markers(
            source,
            pack["headers"],
            weight_map,
            [
                "head",
                "layers.0.attn.wq_a",
                "layers.18.ffn.experts.0.w1",
                "layers.29.ffn.shared_experts.w2",
                "mtp.0.attn.wq_a",
            ],
            report,
        )
        verify_shipped(
            pack["shipped"],
            facts,
            pack["manifest"],
            marker_samples,
            report,
        )
        if pack["manifest"] is not None:
            verify_manifest(
                pack["manifest"],
                tensor_meta,
                exl3_bits,
                pack["shipped"],
                pack["config"],
                report,
            )
        report.heading("config checks")
        quant = pack["config"].get("quantization_config", {})
        tc = pack["config"].get("text_config", pack["config"])
        report.check(
            int(tc["num_hidden_layers"]) == facts["n_layers"]
            and quant.get("codebook") == "mul1"
            and quant.get("head_bits") == facts["head_bits"]
            and quant.get("mtp_bits") == facts["mtp_bits"],
            "text_config and quantization_config agree with the headers",
            f"layers={facts['n_layers']}, head_bits={quant.get('head_bits')}, "
            f"mtp_bits={quant.get('mtp_bits')}",
        )
        extended = facts["extended"]
        extended["mul1_multiplier"] = pack["shipped"].get("mul1_multiplier")
        extended["mul1_marker_i32"] = pack["shipped"].get("mul1_marker_i32")
        ordered = {
            "schema_version": 2,
            "codebook": extended["codebook"],
            "mul1_multiplier": extended["mul1_multiplier"],
            "mul1_marker_i32": extended["mul1_marker_i32"],
            "routed": extended["routed"],
            "shared": extended["shared"],
            "shared_experts": extended["shared_experts"],
            **(
                {"shared_overrides": pack["shipped"]["shared_overrides"]}
                if "shared_overrides" in pack["shipped"]
                else {}
            ),
            "attn_default": extended["attn_default"],
            "attn": extended["attn"],
            "engram": extended["engram"],
            "engram_qk_dtype": extended.get("engram_qk_dtype"),
            "engram_wkv_native": extended.get("engram_wkv_native"),
            "indexer_wk_bits": extended["indexer_wk_bits"],
            "indexer_wk_native": extended.get("indexer_wk_native"),
            "head_bits": extended["head_bits"],
            "mtp_bits": extended["mtp_bits"],
            "num_hidden_layers": extended["num_hidden_layers"],
        }
        extended = {
            key: value
            for key, value in ordered.items()
            if value is not None
        }
        report.heading("extended k-map schema (schema_version 2)")
        for line in SCHEMA_DOC.splitlines():
            report.info(line)
    except (KMapError, OSError, ValueError, KeyError) as exc:
        print(report.render(), file=sys.stderr)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(report.render(), file=sys.stderr)
    if report.problems:
        print(
            f"FAILED: {len(report.problems)} verification problem(s)",
            file=sys.stderr,
        )
        return 1
    text = json.dumps(extended, indent=2) + "\n"
    if output_path is None:
        sys.stdout.write(text)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text)
        print(f"wrote {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
