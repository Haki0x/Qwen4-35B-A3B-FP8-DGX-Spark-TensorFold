#!/usr/bin/env python3
"""Convert the pinned AEON4-35B-A3B-LIBERATED-FP8 checkpoint into the layout the
TensorFold FP8 Flash Next loader serves.

AEON4 ships routed experts as 128x128 block-scaled E4M3 (already the layout the
engine reads), dense projections as per-output-channel E4M3 with F32
`weight_scale`, the MTP head with fused BF16 experts, and BF16 PLE n-gram shards.
This script builds a small overlay directory (MODEL_DIR) that symlinks the raw
shards and adds:

  * BF16 dense projection weights (dequantized from AEON4's per-channel FP8),
  * per-expert block-FP8 MTP weights (split from the fused BF16 MTP tensors),
  * a converted config.json/index.json accepted by the engine's FP8 path.

It is deterministic and idempotent; `prepare.sh` verifies pinned SHA-256 hashes of
the generated files after running it. Requires numpy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment error path
    sys.exit("aeon4_convert.py needs numpy (python3 -c 'import numpy' failed): %s" % exc)

CONVERT_VERSION = "1"
DENSE_SHARDS = 4
MTP_EXPERTS = 256
MTP_FUSED_KEYS = (
    "mtp.layers.0.mlp.experts.gate_up_proj",
    "mtp.layers.0.mlp.experts.down_proj",
)
MTP_CONVERTED_NAME = "model-aeon4-mtp.safetensors"
MTP_PREFIX = "mtp.layers.0.mlp.experts"
EXPERT_FILENAME_PREFIX = "model-q-model-"
EXPERT_FILENAME_SUFFIX = "-of-00004.safetensors"
DENSE_FILENAME_PREFIX = "model-aeon4-dense-"
SYMLINK_FILES = (
    "model-mtp.safetensors",
    "model-ngram-00001-of-00010.safetensors",
    "model-ngram-00002-of-00010.safetensors",
    "model-ngram-00003-of-00010.safetensors",
    "model-ngram-00004-of-00010.safetensors",
    "model-ngram-00005-of-00010.safetensors",
    "model-ngram-00006-of-00010.safetensors",
    "model-ngram-00007-of-00010.safetensors",
    "model-ngram-00008-of-00010.safetensors",
    "model-ngram-00009-of-00010.safetensors",
    "model-ngram-00010-of-00010.safetensors",
    "model-ngram-extra.safetensors",
    "model-q-model-00001-of-00004.safetensors",
    "model-q-model-00002-of-00004.safetensors",
    "model-q-model-00003-of-00004.safetensors",
    "model-q-model-00004-of-00004.safetensors",
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
    "README-tokenizer.md",
)
TOKENIZER_COMPAT_FILES = (
    "chat_template.jinja",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def e4m3_lut() -> np.ndarray:
    """All 256 E4M3FN codes as float32 (NaN for the two NaN codes)."""
    vals = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp = (code >> 3) & 0xF
        frac = code & 0x7
        if exp == 0:
            value = (frac / 8.0) * (2.0**-6)
        elif exp == 15 and frac == 7:
            value = float("nan")
        else:
            value = (1.0 + frac / 8.0) * (2.0 ** (exp - 7))
        vals[code] = sign * value
    return vals


E4M3_LUT = e4m3_lut()
# Sorted finite E4M3 codes/values for nearest quantization.
_E4M3_CODES = np.array(
    [c for c in range(256) if not (c in (0x7F, 0xFF))], dtype=np.uint8
)
_E4M3_ORDER = np.argsort(E4M3_LUT[_E4M3_CODES], kind="stable")
_E4M3_SORTED_CODES = _E4M3_CODES[_E4M3_ORDER]
_E4M3_SORTED_VALUES = E4M3_LUT[_E4M3_SORTED_CODES]


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """Exact BF16 uint16 -> float32 widening."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bytes(values: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 (round-to-nearest-even) as little-endian uint16."""
    f = np.ascontiguousarray(values, dtype=np.float32)
    bits = f.view(np.uint32)
    # RNE: add 0x7fff + lsb, then truncate the low 16 bits. NaN payloads keep their sign.
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    nan = np.isnan(f)
    out = rounded.astype(np.uint16)
    if nan.any():
        out = np.where(nan, ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return out.astype("<u2", copy=False)


def quantize_e4m3(values: np.ndarray) -> np.ndarray:
    """Nearest E4M3FN code for every float32 value (values already clipped), ties to even."""
    x = np.clip(values, -448.0, 448.0)
    pos = np.searchsorted(_E4M3_SORTED_VALUES, x)
    hi = np.clip(pos, 0, len(_E4M3_SORTED_VALUES) - 1)
    lo = np.clip(pos - 1, 0, len(_E4M3_SORTED_VALUES) - 1)
    d_lo = np.abs(x - _E4M3_SORTED_VALUES[lo])
    d_hi = np.abs(_E4M3_SORTED_VALUES[hi] - x)
    lo_code = _E4M3_SORTED_CODES[lo]
    hi_code = _E4M3_SORTED_CODES[hi]
    tie = d_lo == d_hi
    # IEEE ties-to-even: the adjacent representable value with an even significand LSB wins.
    tie_choose_lo = (lo_code & np.uint8(1)) == 0
    choose_lo = (d_lo < d_hi) | (tie & tie_choose_lo)
    codes = np.where(choose_lo, lo_code, hi_code)
    return codes.astype(np.uint8, copy=False)


def quantize_fp8_block(weight_bf16_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BF16 [n, k] tensor -> E4M3 [n, k] + F32 [n/128, k/128] 128x128 block scales."""
    if weight_bf16_u16.ndim != 2:
        raise ValueError("expected a 2D tensor")
    n, k = weight_bf16_u16.shape
    if n % 128 or k % 128:
        raise ValueError(f"tensor shape [{n}, {k}] is not 128-aligned")
    nb, kb = n // 128, k // 128
    f32 = bf16_to_f32(weight_bf16_u16)
    blocks = f32.reshape(nb, 128, kb, 128).transpose(0, 2, 1, 3).reshape(nb, kb, 128, 128)
    amax = np.max(np.abs(blocks), axis=(2, 3))
    scales = (amax / np.float32(448.0)).astype(np.float32)
    safe = np.where(scales > 0, scales, np.float32(1.0))[:, :, None, None]
    codes = quantize_e4m3(blocks / safe)
    codes = np.where(scales[:, :, None, None] > 0, codes, np.zeros_like(codes))
    codes = codes.transpose(0, 2, 1, 3).reshape(n, k).astype(np.uint8, copy=False)
    return codes, scales


def load_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen == 0 or hlen > (1 << 30):
            raise ValueError(f"{path}: invalid safetensors header length {hlen}")
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen


def tensor_meta(header: dict, path: Path, key: str) -> dict:
    meta = header.get(key)
    if not isinstance(meta, dict):
        raise KeyError(f"{path}: missing tensor {key}")
    return meta


def memmap_tensor(path: Path, header: dict, data_start: int, key: str, dtype):
    meta = tensor_meta(header, path, key)
    begin, end = meta["data_offsets"]
    shape = meta["shape"]
    return np.memmap(path, dtype=dtype, mode="r", offset=data_start + begin, shape=tuple(shape))


def write_safetensors(path: Path, entries: list[tuple[str, str, list[int], callable]]) -> None:
    """Write deterministic safetensors; each entry supplies dtype, shape and a bytes() callback."""
    tmp = path.with_name(path.name + ".tmp")
    header: dict[str, dict] = {}
    offset = 0
    for key, dtype, shape, _ in entries:
        count = 1
        for dim in shape:
            count *= int(dim)
        width = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}[dtype]
        size = count * width
        header[key] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, offset + size]}
        offset += size
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (8 - len(hb) % 8) % 8
    hb += b" " * pad
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(hb)))
        out.write(hb)
        written = 0
        for key, dtype, shape, produce in entries:
            data = produce()
            expect = header[key]["data_offsets"][1] - header[key]["data_offsets"][0]
            if len(data) != expect:
                raise ValueError(f"{path}:{key}: produced {len(data)} bytes, expected {expect}")
            out.write(data)
            written += len(data)
    if written != offset:
        raise ValueError(f"{path}: wrote {written} bytes, expected {offset}")
    os.replace(tmp, path)


def convert_dense_shard(raw_dir: Path, out_dir: Path, src_name: str, dst_name: str, keys: list[str]) -> int:
    src_path = raw_dir / src_name
    header, data_start = load_header(src_path)
    entries: list[tuple[str, str, list[int], callable]] = []
    total = 0
    for key in sorted(keys):
        if not key.endswith(".weight"):
            raise ValueError(f"unexpected dense key {key}")
        scale_key = key[: -len(".weight")] + ".weight_scale"
        wmeta = tensor_meta(header, src_path, key)
        smeta = tensor_meta(header, src_path, scale_key)
        if wmeta["dtype"] != "F8_E4M3" or len(wmeta["shape"]) != 2:
            raise ValueError(f"{src_path}:{key}: expected 2D F8_E4M3, got {wmeta}")
        n, k = wmeta["shape"]
        if smeta["dtype"] != "F32" or smeta["shape"] != [n]:
            raise ValueError(f"{src_path}:{scale_key}: expected F32 [{n}], got {smeta}")
        if wmeta["data_offsets"][1] - wmeta["data_offsets"][0] != n * k:
            raise ValueError(f"{src_path}:{key}: weight size does not match shape")

        def produce(key=key, scale_key=scale_key, src_path=src_path, header=header, data_start=data_start, n=n, k=k):
            codes = np.asarray(memmap_tensor(src_path, header, data_start, key, np.uint8))
            scales = np.asarray(memmap_tensor(src_path, header, data_start, scale_key, "<f4"))
            values = E4M3_LUT[codes].astype(np.float32, copy=False)
            values *= scales[:, None]
            out = f32_to_bf16_bytes(values)
            return out.tobytes()

        size = n * k * 2
        total += size
        entries.append((key, "BF16", [n, k], produce))
    write_safetensors(out_dir / dst_name, entries)
    return total


def convert_mtp_shard(raw_dir: Path, out_dir: Path) -> int:
    src_path = raw_dir / "model-mtp.safetensors"
    header, data_start = load_header(src_path)
    gu_meta = tensor_meta(header, src_path, MTP_FUSED_KEYS[0])
    dn_meta = tensor_meta(header, src_path, MTP_FUSED_KEYS[1])
    if gu_meta["dtype"] != "BF16" or gu_meta["shape"] != [MTP_EXPERTS, 1024, 2048]:
        raise ValueError(f"{src_path}:{MTP_FUSED_KEYS[0]}: unexpected tensor {gu_meta}")
    if dn_meta["dtype"] != "BF16" or dn_meta["shape"] != [MTP_EXPERTS, 2048, 512]:
        raise ValueError(f"{src_path}:{MTP_FUSED_KEYS[1]}: unexpected tensor {dn_meta}")
    gate_up = memmap_tensor(src_path, header, data_start, MTP_FUSED_KEYS[0], "<u2")
    down = memmap_tensor(src_path, header, data_start, MTP_FUSED_KEYS[1], "<u2")

    entries: list[tuple[str, str, list[int], callable]] = []
    total = 0
    for expert in range(MTP_EXPERTS):
        outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        gu = np.array(gate_up[expert], dtype=np.uint16, copy=True)
        outputs["gate_proj"] = quantize_fp8_block(gu[:512, :])
        outputs["up_proj"] = quantize_fp8_block(gu[512:, :])
        outputs["down_proj"] = quantize_fp8_block(np.array(down[expert], dtype=np.uint16, copy=True))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            codes, scales = outputs[proj]
            wkey = f"{MTP_PREFIX}.{expert}.{proj}.weight"
            skey = f"{MTP_PREFIX}.{expert}.{proj}.weight_scale_inv"
            wshape = list(codes.shape)
            sshape = list(scales.shape)

            def produce_w(codes=codes):
                return np.ascontiguousarray(codes, dtype=np.uint8).tobytes()

            def produce_s(scales=scales):
                return np.ascontiguousarray(scales, dtype="<f4").tobytes()

            total += codes.size + scales.size * 4
            entries.append((wkey, "F8_E4M3", wshape, produce_w))
            entries.append((skey, "F32", sshape, produce_s))
    write_safetensors(out_dir / MTP_CONVERTED_NAME, entries)
    return total


def ensure_symlink(src: Path, dst: Path) -> None:
    target = str(src.resolve())
    if dst.is_symlink():
        if os.readlink(dst) == target:
            return
        dst.unlink()
    elif dst.exists():
        if dst.is_file() and os.path.samefile(dst, src):
            return
        raise FileExistsError(f"{dst} exists and is not a symlink to {target}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, dst)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_stamp(script_hash: str, raw_index_sha: str, out_dir: Path, outputs: list[str]) -> str:
    lines = [f"v{CONVERT_VERSION}", f"script={script_hash}", f"raw_index={raw_index_sha}"]
    for name in outputs:
        lines.append(f"output={name}:{file_sha256(out_dir / name)}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="rebuild even if the stamp matches")
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    if raw_dir == out_dir:
        sys.exit("raw_dir and out_dir must be different directories (refusing to overwrite raw checkpoint metadata)")
    raw_idx_path = raw_dir / "model.safetensors.index.json"
    raw_cfg_path = raw_dir / "config.json"
    if not raw_idx_path.is_file() or not raw_cfg_path.is_file():
        sys.exit(f"{raw_dir} is not an AEON4 raw checkpoint (missing config.json or index)")

    raw_index_bytes = raw_idx_path.read_bytes()
    raw_index = json.loads(raw_index_bytes)
    wm = raw_index.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        sys.exit("empty weight_map in raw model.safetensors.index.json")

    for name in SYMLINK_FILES:
        if not (raw_dir / name).is_file():
            sys.exit(f"missing raw AEON4 file: {name}")
    for name in TOKENIZER_COMPAT_FILES:
        if not (raw_dir / "tokenizer-compat" / name).is_file():
            sys.exit(f"missing raw tokenizer-compat file: {name}")

    for i in range(1, DENSE_SHARDS + 1):
        src = f"{EXPERT_FILENAME_PREFIX}{i:05d}{EXPERT_FILENAME_SUFFIX}"
        if src not in set(wm.values()):
            sys.exit(f"expected {src} in the raw AEON4 index")
    if not all(name in SYMLINK_FILES for name in [f"{EXPERT_FILENAME_PREFIX}{i:05d}{EXPERT_FILENAME_SUFFIX}" for i in range(1, DENSE_SHARDS + 1)]):
        sys.exit("internal file list mismatch")

    # Dense per-channel FP8 targets: <stem>.weight + <stem>.weight_scale.
    dense_keys = [
        key
        for key in wm
        if key.endswith(".weight") and (key[: -len(".weight")] + ".weight_scale") in wm
    ]
    if len(dense_keys) != 320:
        sys.exit(f"expected 320 AEON4 dense FP8 projections, found {len(dense_keys)}")
    dense_set = set(dense_keys)
    dense_scale_set = {key[: -len(".weight")] + ".weight_scale" for key in dense_keys}
    if len(dense_scale_set) != 320:
        sys.exit("dense scale key set is not one-to-one with dense weights")

    # MTP fused experts must be the only remaining special layout in model-mtp.safetensors.
    mtp_map = {key for key, name in wm.items() if name == "model-mtp.safetensors"}
    if set(MTP_FUSED_KEYS) - mtp_map:
        sys.exit("raw model-mtp.safetensors is missing fused expert tensors")
    mtp_header, _ = load_header(raw_dir / "model-mtp.safetensors")
    gu_meta = tensor_meta(mtp_header, raw_dir / "model-mtp.safetensors", MTP_FUSED_KEYS[0])
    dn_meta = tensor_meta(mtp_header, raw_dir / "model-mtp.safetensors", MTP_FUSED_KEYS[1])
    if gu_meta["dtype"] != "BF16" or dn_meta["dtype"] != "BF16":
        sys.exit("AEON4 MTP fused experts are not BF16")

    # Raw dense byte counts for metadata.total_size.
    raw_headers: dict[str, tuple[dict, int]] = {}
    for name in sorted(set(wm.values())):
        if name in SYMLINK_FILES and name.startswith("model-q-model-"):
            raw_headers[name] = load_header(raw_dir / name)
    dense_fp8_bytes = 0
    dense_scale_bytes = 0
    dense_by_src: dict[str, list[str]] = {}
    for key in dense_keys:
        name = wm[key]
        header, _ = raw_headers[name]
        wmeta = tensor_meta(header, raw_dir / name, key)
        smeta = tensor_meta(header, raw_dir / name, key[: -len(".weight")] + ".weight_scale")
        dense_fp8_bytes += wmeta["data_offsets"][1] - wmeta["data_offsets"][0]
        dense_scale_bytes += smeta["data_offsets"][1] - smeta["data_offsets"][0]
        dense_by_src.setdefault(name, []).append(key)
    dense_bf16_bytes = dense_fp8_bytes * 2

    raw_total = int((raw_index.get("metadata") or {}).get("total_size") or 0)
    raw_mtp_bytes = (
        gu_meta["data_offsets"][1]
        - gu_meta["data_offsets"][0]
        + dn_meta["data_offsets"][1]
        - dn_meta["data_offsets"][0]
    )
    # 256 experts x (gate + up + down): E4M3 weights and F32 [n/128, k/128] scales.
    mtp_new_bytes = MTP_EXPERTS * (
        (512 * 2048 * 2 + 2048 * 512) + (4 * 16 * 2 + 16 * 4) * 4
    )

    stamp_path = out_dir / ".aeon4-convert-stamp"
    script_hash = script_sha256()
    raw_index_sha = hashlib.sha256(raw_index_bytes).hexdigest()
    dense_names = [f"{DENSE_FILENAME_PREFIX}{i:05d}-of-0000{DENSE_SHARDS}.safetensors" for i in range(1, DENSE_SHARDS + 1)]
    expected_outputs = dense_names + [MTP_CONVERTED_NAME, "config.json", "model.safetensors.index.json"]

    out_dir.mkdir(parents=True, exist_ok=True)
    # Repair/verify every overlay link even when generated outputs are up to date: moving the
    # raw checkpoint must never leave stale absolute symlinks in the mounted overlay.
    for name in SYMLINK_FILES:
        ensure_symlink(raw_dir / name, out_dir / name)
    for name in TOKENIZER_COMPAT_FILES:
        ensure_symlink(raw_dir / "tokenizer-compat" / name, out_dir / "tokenizer-compat" / name)

    def output_is_regular(name: str) -> bool:
        path = out_dir / name
        return path.is_file() and not path.is_symlink()

    if not args.force and stamp_path.is_file() and all(output_is_regular(n) for n in expected_outputs):
        recorded = stamp_path.read_text()
        try:
            fresh = expected_stamp(script_hash, raw_index_sha, out_dir, expected_outputs)
        except OSError:
            fresh = ""
        if recorded == fresh:
            print(f"AEON4 overlay up to date in {out_dir}")
            return 0

    # Symlink raw shards and metadata; write converted config/index/dense/MTP outputs.

    # Convert dense FP8 -> BF16, one output file per raw q-model shard.
    converted_dense_bytes = 0
    for i in range(1, DENSE_SHARDS + 1):
        src_name = f"{EXPERT_FILENAME_PREFIX}{i:05d}{EXPERT_FILENAME_SUFFIX}"
        dst_name = dense_names[i - 1]
        keys = dense_by_src.get(src_name, [])
        if not keys:
            sys.exit(f"no dense projections found in {src_name}")
        converted_dense_bytes += convert_dense_shard(raw_dir, out_dir, src_name, dst_name, keys)

    converted_mtp_bytes = convert_mtp_shard(raw_dir, out_dir)

    # Build the converted weight map.
    new_map: dict[str, str] = {}
    for key, name in wm.items():
        if key in dense_set:
            src_index = int(name[len(EXPERT_FILENAME_PREFIX) : len(EXPERT_FILENAME_PREFIX) + 5])
            if not 1 <= src_index <= DENSE_SHARDS:
                sys.exit(f"unexpected source shard {name} for {key}")
            new_map[key] = dense_names[src_index - 1]
        elif key in dense_scale_set or key in MTP_FUSED_KEYS:
            continue
        else:
            new_map[key] = name
    for expert in range(MTP_EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "weight_scale_inv"):
                new_map[f"{MTP_PREFIX}.{expert}.{proj}.{suffix}"] = MTP_CONVERTED_NAME
    if len(new_map) != len(wm) - len(dense_scale_set) - len(MTP_FUSED_KEYS) + MTP_EXPERTS * 3 * 2:
        sys.exit("converted weight map count mismatch")

    total_size = raw_total - dense_fp8_bytes - dense_scale_bytes + dense_bf16_bytes - raw_mtp_bytes + mtp_new_bytes
    if total_size <= 0:
        total_size = (raw_total or 80031542104) - dense_fp8_bytes - dense_scale_bytes + dense_bf16_bytes - raw_mtp_bytes + mtp_new_bytes
    new_index = {"metadata": dict(raw_index.get("metadata") or {}), "weight_map": new_map}
    new_index["metadata"]["total_size"] = total_size
    # Write converted config: identical to stock Qwen4 except the quantization block,
    # which selects the engine's existing block-FP8 + BF16-dense path.
    raw_cfg = json.loads(raw_cfg_path.read_text())
    raw_cfg["quantization_config"] = {
        "quant_method": "fp8",
        "weight_per_tensor": False,
        "act_per_tensor": False,
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    cfg_tmp = out_dir / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(raw_cfg, indent=2) + "\n")
    os.replace(cfg_tmp, out_dir / "config.json")
    idx_tmp = out_dir / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps(new_index, separators=(",", ":")) + "\n")
    os.replace(idx_tmp, out_dir / "model.safetensors.index.json")
    stamp_path.write_text(expected_stamp(script_hash, raw_index_sha, out_dir, expected_outputs))
    print(
        f"AEON4 overlay ready in {out_dir}: {len(new_map)} tensors, "
        f"dense BF16 {converted_dense_bytes / 1e9:.2f} GB, MTP FP8 {converted_mtp_bytes / 1e9:.2f} GB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
