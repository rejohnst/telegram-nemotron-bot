"""Inkling LoRA conversion on a synthetic adapter with the published layout."""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "convert_lora", ROOT / "inference" / "inkling" / "convert_lora.py")
convert_lora = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(convert_lora)

# The published adapter's shapes: hidden 2304, q 3072, k/v 1024, rank 16.
SHAPES = {
    "q": {"A": [16, 2304], "B": [3072, 16]},
    "k": {"A": [16, 2304], "B": [1024, 16]},
    "v": {"A": [16, 2304], "B": [1024, 16]},
    "o": {"A": [16, 3072], "B": [2304, 16]},
}
SOURCE_CONFIG = {
    "auto_mapping": {"base_model_class": "Inkling2LoopForConditionalGeneration"},
    "base_model_name_or_path": "unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
    "bias": "none",
    "lora_alpha": 32,
    "modules_to_save": None,
    "peft_type": "LORA",
    "r": 16,
    "revision": "22035f8bf3fd71a588d78591f8b3ec45c0994524",
    "target_modules": r".*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear",
    "task_type": "CAUSAL_LM",
    "use_dora": False,
    "use_rslora": False,
}


def source_key(layer, projection, side):
    return (f"base_model.model.model.language_model.layers.{layer}.self_attn."
            f"{projection}_proj.linear.lora_{side}.weight")


def tensors(dtype="BF16"):
    """Header entries and data, each tensor's bytes holding its own index."""
    header, chunks, offset = {}, [], 0
    width = {"F32": 4, "F16": 2, "BF16": 2}[dtype]
    for layer in range(24):
        for projection, sides in SHAPES.items():
            for side, shape in sides.items():
                size = shape[0] * shape[1] * width
                header[source_key(layer, projection, side)] = {
                    "dtype": dtype, "shape": shape,
                    "data_offsets": [offset, offset + size],
                }
                chunks.append(bytes([len(chunks) % 251]) * size)
                offset += size
    return header, b"".join(chunks)


def write(path, header, data):
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def read(path):
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    return length, json.loads(raw[8:8 + length]), raw[8 + length:]


class ConvertLoRATests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "source"
        self.destination = Path(directory.name) / "destination"
        self.source.mkdir()
        self.write_source(SOURCE_CONFIG, *tensors())

    def write_source(self, config, header, data):
        (self.source / "adapter_config.json").write_text(json.dumps(config))
        header = dict(header, __metadata__={"format": "pt"})
        write(self.source / "adapter_model.safetensors", header, data)

    def convert(self):
        return convert_lora.main(["convert_lora.py", str(self.source), str(self.destination)])

    def test_renames_every_tensor_and_keeps_bytes(self):
        source_header, source_data = tensors()
        self.assertEqual(self.convert(), 0)
        length, header, data = read(self.destination / "adapter_model.safetensors")

        self.assertEqual(length % 8, 0)
        self.assertEqual(header.pop("__metadata__"), {"format": "pt"})
        self.assertEqual(len(header), 192)
        self.assertEqual(data, source_data)
        names = {"q": "wq_du", "k": "wk_dv", "v": "wv_dv", "o": "wo_ud"}
        for layer in (0, 23):
            for projection, name in names.items():
                for side in "AB":
                    converted = header[f"base_model.model.model.llm.layers.{layer}"
                                       f".attn.{name}.lora_{side}.weight"]
                    self.assertEqual(converted,
                                     source_header[source_key(layer, projection, side)])

    def test_folds_scale_into_alpha_and_targets_checkpoint_names(self):
        self.assertEqual(self.convert(), 0)
        config = json.loads((self.destination / "adapter_config.json").read_text())
        self.assertEqual(config["r"], 16)
        self.assertEqual(config["lora_alpha"], 16)  # alpha / r: 2.0 -> 1.0
        self.assertIsInstance(config["lora_alpha"], int)
        self.assertEqual(config["target_modules"], ["wq_du", "wk_dv", "wv_dv", "wo_ud"])
        self.assertEqual(config["base_model_name_or_path"], "thinkingmachines/Inkling-2-Mini")
        self.assertNotIn("auto_mapping", config)
        self.assertNotIn("revision", config)

    def test_accepts_float32_as_published(self):
        self.write_source(SOURCE_CONFIG, *tensors("F32"))
        self.assertEqual(self.convert(), 0)

    def test_rejects_unexpected_tensor(self):
        header, data = tensors()
        header["base_model.model.lm_head.lora_A.weight"] = header.pop(source_key(0, "q", "A"))
        self.write_source(SOURCE_CONFIG, header, data)
        self.assertEqual(self.convert(), 1)
        self.assertFalse((self.destination / "adapter_model.safetensors").exists())

    def test_rejects_wrong_shape(self):
        header, data = tensors()
        header[source_key(5, "k", "B")]["shape"] = [3072, 16]
        self.write_source(SOURCE_CONFIG, header, data)
        self.assertEqual(self.convert(), 1)

    def test_rejects_missing_tensor(self):
        header, data = tensors()
        del header[source_key(23, "o", "B")]
        self.write_source(SOURCE_CONFIG, header, data[:-2304 * 16 * 2])
        self.assertEqual(self.convert(), 1)

    def test_rejects_truncated_data(self):
        header, data = tensors()
        self.write_source(SOURCE_CONFIG, header, data[:-1])
        self.assertEqual(self.convert(), 1)

    def test_rejects_unexpected_config(self):
        for key, value in [("r", 32), ("lora_alpha", 64), ("use_dora", True),
                           ("use_rslora", True), ("modules_to_save", ["lm_head"])]:
            with self.subTest(key=key):
                self.write_source(dict(SOURCE_CONFIG, **{key: value}), *tensors())
                self.assertEqual(self.convert(), 1)


if __name__ == "__main__":
    unittest.main()
