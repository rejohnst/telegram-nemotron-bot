"""Mistral 5 image inputs and variant entrypoint; no GPU, Docker or downloads."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "inference" / "mistral5"
ENTRYPOINT = IMAGE / "entrypoint.sh"
FORK_COMMIT = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
PATCH_SHA256 = "4bca1f46d25c94cf0184e0c9f4a4a0bf7b9225fc42ab62b6fdb65b422324dec4"
BASE_DISABLED = {
    "FlashInferCutedslMxfp8LinearKernel", "FlashInferCutlassMxfp8LinearKernel",
    "MarlinMxfp8LinearKernel", "B12xNvFp4W4A16LinearKernel",
    "FlashInferCuteDslNvFp4W4A16LinearKernel", "MarlinNvFp4LinearKernel",
    "MarlinLinearKernel", "ConchLinearKernel", "CutlassW4A8LinearKernel",
    "MacheteLinearKernel",
}


def variant_env(variant, **extra):
    """The VLLM_ML5_* and VLLM_DISABLED_KERNELS settings the entrypoint exports."""
    env = {"PATH": os.environ["PATH"], **extra}
    if variant is not None:
        env["MISTRAL5_VARIANT"] = variant
    result = subprocess.run(["bash", str(ENTRYPOINT), "--print-env"], env=env,
                            capture_output=True, text=True)
    return result, dict(line.split("=", 1) for line in result.stdout.splitlines())


@unittest.skipUnless(shutil.which("bash"), "bash is not installed")
class EntrypointTests(unittest.TestCase):
    def test_default_is_e32(self):
        result, env = variant_env(None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(env, variant_env("E32")[1])
        self.assertEqual(env["VLLM_ML5_ONLINE_INT4"], "1")
        self.assertEqual(env["VLLM_ML5_INT4_LM_HEAD"], "1")
        self.assertEqual(env["VLLM_ML5_INT4_GROUP_SIZE"], "32")
        self.assertEqual(env["VLLM_ML5_KEEP_ATTN"], "1")
        self.assertEqual(env["VLLM_ML5_KEEP_LATENT"], "1")
        self.assertEqual(set(env["VLLM_DISABLED_KERNELS"].split(",")),
                         BASE_DISABLED | {"B12xMxfp8LinearKernel", "EmulationMxfp8LinearKernel"})

    def test_e_uses_group_16(self):
        _, env = variant_env("E")
        self.assertEqual(env["VLLM_ML5_INT4_GROUP_SIZE"], "16")
        self.assertEqual(env["VLLM_ML5_ONLINE_INT4"], "1")

    def test_mxfp8_variants(self):
        _, env = variant_env("B")
        self.assertEqual(set(env), {"VLLM_ML5_ONLINE_MXFP8", "VLLM_ML5_MXFP8_LM_HEAD",
                                    "VLLM_DISABLED_KERNELS"})
        self.assertEqual(env["VLLM_ML5_ONLINE_MXFP8"], "1")
        self.assertEqual(env["VLLM_ML5_MXFP8_LM_HEAD"], "1")
        self.assertEqual(set(env["VLLM_DISABLED_KERNELS"].split(",")), BASE_DISABLED)
        self.assertNotIn("VLLM_ML5_ONLINE_INT4", env)
        _, env = variant_env("A")
        self.assertEqual(env["VLLM_ML5_ONLINE_MXFP8"], "1")
        self.assertNotIn("VLLM_ML5_MXFP8_LM_HEAD", env)
        _, env = variant_env("S2")
        self.assertEqual(set(env), {"VLLM_DISABLED_KERNELS"})

    def test_stock_clears_stale_switches(self):
        result, env = variant_env("stock", VLLM_ML5_ONLINE_INT4="1",
                                  VLLM_DISABLED_KERNELS="MarlinLinearKernel")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(env, {})

    def test_other_variants_clear_stale_switches(self):
        _, env = variant_env("B", VLLM_ML5_ONLINE_INT4="1", VLLM_ML5_KEEP_ATTN="1")
        self.assertNotIn("VLLM_ML5_ONLINE_INT4", env)
        self.assertNotIn("VLLM_ML5_KEEP_ATTN", env)

    def serve(self, **extra):
        """Run the entrypoint with stub python3 (snapshot_download) and vllm."""
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        snapshot = work / "snapshot"
        snapshot.mkdir()
        (work / "python3").write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" > {work}/python-args\n'
            f'echo progress-noise\necho {snapshot}\n')
        (work / "vllm").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        for stub in ("python3", "vllm"):
            (work / stub).chmod(0o755)
        env = {"PATH": f"{work}:{os.environ['PATH']}",
               "MISTRAL5_MODEL_REPO": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
               "MISTRAL5_MODEL_REVISION": "734979ee6f2e51b194a223139ce58b00f7a6dde2",
               **extra}
        result = subprocess.run(["bash", str(ENTRYPOINT), "--max-model-len", "524288"],
                                env=env, capture_output=True, text=True)
        python_args = (work / "python-args").read_text().splitlines() \
            if (work / "python-args").exists() else []
        return result, snapshot, python_args

    def test_serves_the_downloaded_snapshot_path(self):
        result, snapshot, python_args = self.serve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ["serve", str(snapshot), "--max-model-len", "524288"])
        self.assertEqual(python_args[0], "-I")
        self.assertEqual(python_args[-2:], ["mistralai/NemoChonk-Nano-95B-A7B-Preview",
                                            "734979ee6f2e51b194a223139ce58b00f7a6dde2"])

    def test_revision_must_be_a_full_commit(self):
        result, _, python_args = self.serve(MISTRAL5_MODEL_REVISION="main")
        self.assertEqual(result.returncode, 2)
        self.assertIn("40-character", result.stderr)
        self.assertEqual(python_args, [])

    def test_unknown_variant_is_rejected(self):
        result, _ = variant_env("C")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown MISTRAL5_VARIANT=C", result.stderr)


class ImageInputTests(unittest.TestCase):
    def test_vendored_patch_is_the_pinned_upstream_file(self):
        data = (IMAGE / "patches" / "all_patches.diff").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), PATCH_SHA256)
        self.assertIn(PATCH_SHA256, (IMAGE / "NOTICE").read_text())

    def test_dockerfile_pins_every_download(self):
        dockerfile = (IMAGE / "Dockerfile").read_text()
        self.assertRegex(dockerfile, r"(?m)^FROM \S+@sha256:[0-9a-f]{64}$")
        adds = re.findall(r"ADD (--checksum=sha256:[0-9a-f]{64} )?\\\n\s+(https://\S+)", dockerfile)
        self.assertEqual(len(adds), 2)
        for checksum, url in adds:
            with self.subTest(url=url):
                self.assertTrue(checksum, f"{url} has no checksum")
        self.assertIn(f"/tar.gz/{FORK_COMMIT}", dockerfile)
        self.assertIn("git apply --check /opt/mistral5/patches/all_patches.diff", dockerfile)
        self.assertIn('ENTRYPOINT ["/opt/mistral5/entrypoint.sh"]', dockerfile)
        self.assertIn("VLLM_NO_USAGE_STATS=1", dockerfile)

    def test_constraints_keep_the_base_images_torch(self):
        constraints = (IMAGE / "constraints.txt").read_text()
        self.assertIn("torch==2.14.0+cu132", constraints)
        self.assertIn("flashinfer-python==0.7.6.post1", constraints)


if __name__ == "__main__":
    unittest.main()
