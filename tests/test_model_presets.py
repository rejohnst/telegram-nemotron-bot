"""Configuration regressions; no GPU, Docker daemon, model download, or secrets."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
INKLING = "inkling-2-mini-hermes"
MISTRAL5 = "mistral-5-nano"


def backend(preset):
    """The preset's INFERENCE_BACKEND, read the same literal way as the wrapper."""
    for line in preset.read_text().splitlines():
        if line.startswith("INFERENCE_BACKEND="):
            return line.split("=", 1)[1]
    return "nim"


NIM_PRESETS = [p for p in sorted((ROOT / "model-presets").glob("*.env"))
               if backend(p) in ("", "nim")]


class WrapperTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.work = Path(self.directory.name)
        shutil.copy2(ROOT / "compose-model", self.work / "compose-model")
        shutil.copytree(ROOT / "model-presets", self.work / "model-presets")
        (self.work / ".env").write_text("INFERENCE_BACKEND=vllm-bolt\n")
        docker = self.work / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        docker.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.work}:{os.environ['PATH']}")

    def invoke(self, name):
        return subprocess.run(
            ["./compose-model", f"model-presets/{name}.env", "-p", "telegram-bot", "config"],
            cwd=self.work, env=self.env, capture_output=True, text=True,
        )

    def test_bolt_selects_override_and_forwards_arguments(self):
        result = self.invoke("nemotron-3.5-bolt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "compose", "--env-file", ".env", "--env-file",
            "model-presets/nemotron-3.5-bolt.env", "-f", "docker-compose.yml",
            "-f", "docker-compose.bolt.yml", "-p", "telegram-bot", "config",
        ])

    def test_inkling_selects_override_and_forwards_arguments(self):
        result = self.invoke(INKLING)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "compose", "--env-file", ".env", "--env-file",
            f"model-presets/{INKLING}.env", "-f", "docker-compose.yml",
            "-f", "docker-compose.inkling.yml", "-p", "telegram-bot", "config",
        ])

    def test_mistral5_selects_override_and_forwards_arguments(self):
        result = self.invoke(MISTRAL5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "compose", "--env-file", ".env", "--env-file",
            f"model-presets/{MISTRAL5}.env", "-f", "docker-compose.yml",
            "-f", "docker-compose.mistral5.yml", "-p", "telegram-bot", "config",
        ])

    def test_existing_presets_ignore_backend_in_root_env(self):
        self.assertGreater(len(NIM_PRESETS), 0)
        for preset in NIM_PRESETS:
            with self.subTest(preset=preset.name):
                result = self.invoke(preset.stem)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("docker-compose.yml", result.stdout)
                self.assertNotIn("docker-compose.bolt.yml", result.stdout)
                self.assertNotIn("docker-compose.inkling.yml", result.stdout)
                self.assertNotIn("docker-compose.mistral5.yml", result.stdout)

    def test_invalid_backend_is_rejected_without_executing_preset(self):
        (self.work / "model-presets" / "invalid.env").write_text(
            'INFERENCE_BACKEND=$(touch executed)\n'
        )
        result = self.invoke("invalid")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unsupported INFERENCE_BACKEND", result.stderr)
        self.assertFalse((self.work / "executed").exists())

    def test_missing_env_is_actionable(self):
        (self.work / ".env").unlink()
        result = self.invoke("nemotron-3.5-bolt")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing .env", result.stderr)


class ComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker"):
            raise unittest.SkipTest("Docker Compose CLI is not installed")
        check = subprocess.run(["docker", "compose", "version"], capture_output=True)
        if check.returncode:
            raise unittest.SkipTest("Docker Compose CLI is not available")

    def config(self, preset, override=None):
        command = ["docker", "compose", "--env-file", ".env.example",
                   "--env-file", f"model-presets/{preset}.env",
                   "-p", "telegram-bot", "-f", "docker-compose.yml"]
        if override:
            command += ["-f", override]
        command += ["--profile", "web", "config", "--format", "json"]
        # Simulate stale NIM settings in a deployment's shell. Bolt must not
        # forward these, even if they remain in .env or the parent environment.
        env = dict(os.environ, NIM_MODEL_PROFILE="stale-profile",
                   NIM_PASSTHROUGH_ARGS="stale-parser", NGC_API_KEY="test-only")
        result = subprocess.run(command, cwd=ROOT, env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_bolt_replaces_runtime_but_preserves_clients_and_data(self):
        config = self.config("nemotron-3.5-bolt", "docker-compose.bolt.yml")
        services = config["services"]
        nim = services["nim"]
        self.assertEqual(set(nim["environment"]),
                         {"HF_TOKEN", "HF_HOME", "VLLM_USE_V2_MODEL_RUNNER"})
        self.assertEqual(nim["volumes"][0]["source"], "bolt-cache")
        self.assertEqual(len(nim["volumes"]), 1)
        self.assertEqual(nim["ports"][0]["host_ip"], "127.0.0.1")
        self.assertEqual(len(nim["ports"]), 1)
        self.assertEqual(nim["restart"], "always")
        self.assertIn("/health", nim["healthcheck"]["test"][-1])
        self.assertTrue(nim["build"]["context"].endswith("inference/bolt"))
        revision = nim["build"]["args"]["MODEL_REVISION"]
        args = nim["command"]
        self.assertEqual(args[args.index("--revision") + 1], revision)
        self.assertEqual(args[args.index("--code-revision") + 1], revision)
        model = "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"
        self.assertEqual(args[0], model)
        self.assertEqual(services["bot"]["environment"]["MODEL_NAME"], model)
        self.assertEqual(services["bot"]["environment"]["MAX_TOKENS"], "16384")
        self.assertEqual(services["bot"]["volumes"][0]["source"], "bot-data")
        self.assertEqual(services["open-webui"]["volumes"][0]["source"], "openwebui-data")
        for name in ["bot", "open-webui"]:
            self.assertEqual(services[name]["depends_on"]["nim"]["condition"],
                             "service_healthy")

    def test_inkling_replaces_runtime_but_preserves_clients_and_data(self):
        config = self.config(INKLING, "docker-compose.inkling.yml")
        services = config["services"]
        nim = services["nim"]
        self.assertEqual(set(nim["environment"]), {"HF_TOKEN", "HF_HOME"})
        self.assertEqual([v["source"] for v in nim["volumes"]], ["inkling-cache"])
        self.assertEqual(nim["ports"][0]["host_ip"], "127.0.0.1")
        self.assertEqual(len(nim["ports"]), 1)
        self.assertEqual(nim["restart"], "always")
        self.assertIn("/health", nim["healthcheck"]["test"][-1])
        self.assertTrue(nim["build"]["context"].endswith("inference/inkling"))
        self.assertEqual(nim["build"]["args"]["LORA_REVISION"],
                         "9abe79568bf21dd60ca23ee98b8007c7b766fddc")

        args = nim["command"]
        value = lambda flag: args[args.index(flag) + 1]
        base = "thinkingmachines/Inkling-2-Mini"
        revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
        self.assertEqual(args[0], base)
        self.assertEqual(value("--served-model-name"), base)
        self.assertEqual(value("--revision"), revision)
        self.assertEqual(value("--tokenizer-revision"), revision)
        self.assertEqual(json.loads(value("--speculative-config")), {
            "method": "dspark", "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
        })
        self.assertIn("--enable-lora", args)
        self.assertEqual(value("--max-lora-rank"), "16")
        self.assertEqual(value("--lora-modules"),
                         "inkling-2-mini-hermes=/opt/inkling/lora")
        self.assertEqual(value("--reasoning-parser"), "inkling")
        self.assertEqual(value("--tool-call-parser"), "inkling")
        self.assertEqual(json.loads(value("--default-chat-template-kwargs")),
                         {"reasoning_effort": "none"})
        self.assertEqual(value("--max-model-len"), "131072")
        self.assertEqual(value("--gpu-memory-utilization"), "0.5")
        self.assertNotIn("--trust-remote-code", args)

        bot = services["bot"]["environment"]
        self.assertEqual(bot["MODEL_NAME"], base)
        self.assertEqual(bot["REASONING_STYLE"], "inkling")
        self.assertEqual(bot["REASONING_EFFORT"], "high")
        self.assertEqual(bot["MAX_TOKENS"], "16384")
        self.assertEqual(services["bot"]["volumes"][0]["source"], "bot-data")
        self.assertEqual(services["open-webui"]["volumes"][0]["source"], "openwebui-data")
        for name in ["bot", "open-webui"]:
            self.assertEqual(services[name]["depends_on"]["nim"]["condition"],
                             "service_healthy")

    def test_mistral5_replaces_runtime_but_preserves_clients_and_data(self):
        config = self.config(MISTRAL5, "docker-compose.mistral5.yml")
        services = config["services"]
        nim = services["nim"]
        repo = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
        self.assertEqual(nim["environment"], {
            "HF_TOKEN": "", "HF_HOME": "/opt/mistral5/cache/huggingface",
            "MISTRAL5_VARIANT": "E32", "MISTRAL5_MODEL_REPO": repo,
            "MISTRAL5_MODEL_REVISION": revision})
        self.assertEqual([v["source"] for v in nim["volumes"]], ["mistral5-cache"])
        self.assertEqual(nim["ports"][0]["host_ip"], "127.0.0.1")
        self.assertEqual(len(nim["ports"]), 1)
        self.assertEqual(nim["restart"], "always")
        self.assertIn("/health", nim["healthcheck"]["test"][-1])
        self.assertTrue(nim["build"]["context"].endswith("inference/mistral5"))

        args = nim["command"]
        value = lambda flag: args[args.index(flag) + 1]
        # The entrypoint prepends the local snapshot path; the fork needs a directory.
        self.assertEqual(args[0], "--served-model-name")
        self.assertNotIn(repo, args[:1])
        self.assertNotIn("--revision", args)
        names = args.index("--served-model-name")
        self.assertEqual(args[names + 1:names + 3], ["mistral-5-nano", repo])
        for flag in ("--tokenizer-mode", "--config-format", "--load-format",
                     "--reasoning-parser", "--tool-call-parser"):
            self.assertEqual(value(flag), "mistral")
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertEqual(json.loads(value("--speculative-config")),
                         {"method": "mtp", "num_speculative_tokens": 3})
        self.assertEqual(json.loads(value("--override-generation-config")),
                         {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(value("--max-model-len"), "524288")
        self.assertEqual(value("--gpu-memory-utilization"), "0.7")
        self.assertEqual(value("--mm-encoder-attn-backend"), "TORCH_SDPA")
        self.assertNotIn("--trust-remote-code", args)

        bot = services["bot"]["environment"]
        self.assertEqual(bot["MODEL_NAME"], "mistral-5-nano")
        self.assertEqual(bot["REASONING_STYLE"], "mistral")
        self.assertEqual(bot["REASONING_EFFORT"], "high")
        self.assertEqual(bot["TOP_P"], "1.0")
        self.assertEqual(bot["MAX_TOKENS"], "16384")
        self.assertEqual(services["bot"]["volumes"][0]["source"], "bot-data")
        self.assertEqual(services["open-webui"]["volumes"][0]["source"], "openwebui-data")
        for name in ["bot", "open-webui"]:
            self.assertEqual(services[name]["depends_on"]["nim"]["condition"],
                             "service_healthy")

    def test_existing_nim_presets_do_not_gain_vllm_runtime(self):
        self.assertGreater(len(NIM_PRESETS), 0)
        for preset in NIM_PRESETS:
            with self.subTest(preset=preset.name):
                nim = self.config(preset.stem)["services"]["nim"]
                self.assertNotIn("build", nim)
                self.assertIsNone(nim.get("command"))
                self.assertTrue(nim["image"].startswith("nvcr.io/nim/"))
                self.assertEqual(nim["volumes"][0]["source"], "nim-cache")
                self.assertIn("NIM_MAX_MODEL_LEN", nim["environment"])
                self.assertIn("/v1/health/ready", nim["healthcheck"]["test"][-1])


if __name__ == "__main__":
    unittest.main()
