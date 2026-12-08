"""Convert AtomicChat's Inkling-2-Mini Hermes LoRA from Unsloth to vLLM names.

The adapter was trained with Unsloth and names its tensors after the
Transformers modules, for example
``model.language_model.layers.N.self_attn.q_proj.linear.lora_A.weight``.
vLLM's Inkling 2 loader expects the checkpoint's own names
(``model.llm.layers.N.attn.wq_du``), which it packs into ``qkvr``. Nothing in
vLLM maps one onto the other, so an unconverted adapter loads but changes no
layer.

The conversion only renames tensors and rewrites the PEFT config; tensor bytes
are copied unchanged, so no third-party packages are needed. Every name and
shape is checked against the base model's dimensions and anything unexpected
is an error.

The adapter card calibrates the adapter at scale 0.5 (scale 1.0 solved 0/4
calibration tasks). vLLM has no per-adapter scale, so the scale is folded into
``lora_alpha``: vLLM applies ``lora_alpha / r``.

Usage: python3 -I convert_lora.py SOURCE_DIR DEST_DIR
"""

import json
import os
import re
import struct
import sys

# thinkingmachines/Inkling-2-Mini text_config: hidden_size 2304,
# num_attention_heads 24 and num_key_value_heads 8 at head_dim 128.
HIDDEN = 2304
Q_OUT = 24 * 128
KV_OUT = 8 * 128
NUM_LAYERS = 24
RANK = 16
SOURCE_ALPHA = 32
SCALE = 0.5

# Transformers projection -> (checkpoint name, input features, output features).
MODULES = {
    "q": ("wq_du", HIDDEN, Q_OUT),
    "k": ("wk_dv", HIDDEN, KV_OUT),
    "v": ("wv_dv", HIDDEN, KV_OUT),
    "o": ("wo_ud", Q_OUT, HIDDEN),
}
SOURCE_KEY = re.compile(
    r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\."
    r"([qkvo])_proj\.linear\.lora_([AB])\.weight"
)
ALLOWED_DTYPES = {"F32", "F16", "BF16"}
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"


class ConversionError(ValueError):
    pass


def convert_config(config):
    expected = {
        "peft_type": "LORA",
        "r": RANK,
        "lora_alpha": SOURCE_ALPHA,
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "bias": "none",
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ConversionError(
                f"{CONFIG}: {key}={config.get(key)!r}, expected {value!r}"
            )
    for key in ("rank_pattern", "alpha_pattern"):
        if config.get(key):
            raise ConversionError(f"{CONFIG}: unsupported {key}")

    converted = dict(config)
    converted["lora_alpha"] = int(SOURCE_ALPHA * SCALE)
    converted["target_modules"] = [name for name, _, _ in MODULES.values()]
    converted["base_model_name_or_path"] = "thinkingmachines/Inkling-2-Mini"
    # Unsloth's class mapping and base revision describe the training base.
    converted.pop("auto_mapping", None)
    converted.pop("revision", None)
    return converted


def convert_header(header):
    metadata = header.pop("__metadata__", None)
    renamed = {}
    for key, info in header.items():
        match = SOURCE_KEY.fullmatch(key)
        if not match:
            raise ConversionError(f"unexpected tensor: {key}")
        layer, projection, side = int(match[1]), match[2], match[3]
        if layer >= NUM_LAYERS:
            raise ConversionError(f"layer out of range: {key}")
        if info.get("dtype") not in ALLOWED_DTYPES:
            raise ConversionError(f"unsupported dtype {info.get('dtype')}: {key}")
        name, features_in, features_out = MODULES[projection]
        expected = [RANK, features_in] if side == "A" else [features_out, RANK]
        if info.get("shape") != expected:
            raise ConversionError(
                f"{key}: shape {info.get('shape')}, expected {expected}"
            )
        renamed[
            f"base_model.model.model.llm.layers.{layer}.attn.{name}.lora_{side}.weight"
        ] = info

    expected_count = NUM_LAYERS * len(MODULES) * 2
    if len(renamed) != expected_count:
        raise ConversionError(
            f"found {len(renamed)} tensors, expected {expected_count}"
        )
    if metadata is not None:
        renamed["__metadata__"] = metadata
    return renamed


def read_safetensors(path):
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ConversionError(f"{path}: truncated header")
        (length,) = struct.unpack("<Q", prefix)
        header = json.loads(handle.read(length))
        data = handle.read()
    end = max(
        (info["data_offsets"][1] for key, info in header.items()
         if key != "__metadata__"),
        default=0,
    )
    if end != len(data):
        raise ConversionError(f"{path}: data is {len(data)} bytes, expected {end}")
    return header, data


def write_safetensors(path, header, data):
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)  # The format pads with spaces.
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(data)


def convert(source, destination):
    with open(os.path.join(source, CONFIG)) as handle:
        config = convert_config(json.load(handle))
    header, data = read_safetensors(os.path.join(source, WEIGHTS))
    header = convert_header(header)

    os.makedirs(destination, exist_ok=True)
    write_safetensors(os.path.join(destination, WEIGHTS), header, data)
    with open(os.path.join(destination, CONFIG), "w") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    try:
        convert(argv[1], argv[2])
    except (ConversionError, OSError, json.JSONDecodeError) as error:
        print(f"LoRA conversion failed: {error}", file=sys.stderr)
        return 1
    print(f"Converted LoRA for vLLM: {argv[2]} (scale {SCALE} as lora_alpha)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
