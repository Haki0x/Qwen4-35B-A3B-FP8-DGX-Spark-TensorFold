"""Exercise the Linux launcher without model files, Docker or a GPU."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Presets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "models/hf").mkdir(parents=True)
        shutil.copy(ROOT / "start.sh", self.root)
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        # Give inspect a fixed kernel-cache key. Never contact a real daemon.
        docker = self.root / "docker"
        docker.write_text('#!/bin/sh\ncase "$*" in *tf.patches*) echo 0123456789ab;; *) exit 1;; esac\n')
        docker.chmod(0o755)

    def launch(self, **settings):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root),
                   DRY_RUN="1", PREPARE="0", **settings)
        run = subprocess.run(["bash", "start.sh"], cwd=self.root, env=env,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        cmd = shlex.split(run.stdout.split("[dry-run]\n")[-1])
        self.assertEqual(cmd[:2], ["docker", "run"])
        return cmd

    def test_coding_matches_explicit_benchmark_settings(self):
        a = self.launch(PRESET="coding")
        b = self.launch(THINKING_GOVERNOR="auto", PROMPT_CACHE_GIB="12",
                        DRAFTER="mtp", TF_FLASHNEXT_PREFILL_MTP_LEAN="1",
                        TF_FLASHNEXT_DRAFTS="4", TF_FLASHNEXT_DRAFTS_GREEDY="4")
        # Bash may enumerate exported variables in different orders.
        def normalize(cmd):
            env = sorted(cmd[i + 1] for i, t in enumerate(cmd) if t == "-e")
            args = [t for i, t in enumerate(cmd) if t != "-e" and cmd[i - 1] != "-e"]
            return env, args
        self.assertEqual(normalize(a), normalize(b))
        for arg in ("TF_FLASHNEXT_PREFILL_MTP_LEAN=1", "TF_FLASHNEXT_DRAFTS=4",
                    "TF_FLASHNEXT_DRAFTS_GREEDY=4", "--loop-guard", "--tool-think-close",
                    "--reasoning-effort", "auto", "--thinking-reserve", "4096"):
            self.assertIn(arg, a)
        self.assertNotIn("--drafter", a)

    def test_existing_geometry(self):
        for preset, ctx, count, cache in [
            ("default", 524288, 4, 36), ("512k", 524288, 4, 36),
            ("1m-2x", 1048576, 2, 36), ("1m-3x", 1048576, 3, 12),
            ("coding", 524288, 4, 12),
        ]:
            with self.subTest(preset=preset):
                cmd = self.launch(PRESET=preset)
                for flag, n in [("--context", ctx), ("--parallel", count), ("--prompt-cache-gib", cache)]:
                    self.assertEqual(cmd[cmd.index(flag) + 1], str(n))
                if preset != "coding":
                    self.assertNotIn("TF_FLASHNEXT_PREFILL_MTP_LEAN=1", cmd)
                    self.assertNotIn("--reasoning-effort", cmd)

    def test_overrides_and_other_drafters(self):
        (self.root / ".env").write_text("PRESET=coding\nPROMPT_CACHE_GIB=16\n")
        cmd = self.launch(THINKING_GOVERNOR="0", TF_FLASHNEXT_PREFILL_MTP_LEAN="0",
                          PROMPT_CACHE_GIB="24", TF_FLASHNEXT_DRAFTS="1")
        self.assertIn("TF_FLASHNEXT_PREFILL_MTP_LEAN=0", cmd)
        self.assertIn("TF_FLASHNEXT_DRAFTS=1", cmd)
        self.assertNotIn("--reasoning-effort", cmd)
        self.assertEqual(cmd[cmd.index("--prompt-cache-gib") + 1], "24")
        for override, flag in [({"DRAFTER": "dflash2"}, "--drafter"), ({"DRAFTS": "0"}, "--no-drafts")]:
            cmd = self.launch(**override)
            self.assertIn(flag, cmd)
            self.assertNotIn("TF_FLASHNEXT_PREFILL_MTP_LEAN=1", cmd)
            self.assertNotIn("TF_FLASHNEXT_DRAFTS=4", cmd)

    def test_liberated_is_opt_in(self):
        def served_name(cmd):
            return cmd[[i for i, token in enumerate(cmd) if token == "--name"][-1] + 1]

        default = self.launch()
        self.assertNotIn("aeon4-liberated-raw", " ".join(default))
        self.assertEqual(served_name(default), "Qwen4-35B-A3B-FP8")
        raw = self.root / "models/hf/aeon4-liberated-raw"
        model = self.root / "models/hf/AEON4-35B-A3B-LIBERATED-FP8"
        raw.mkdir(parents=True)
        (model / "tokenizer-compat").mkdir(parents=True)
        (model / "config.json").write_text("{}")
        (model / "model.safetensors.index.json").write_text("{}")
        (model / "model-aeon4-dense-00001-of-00004.safetensors").write_bytes(b"")
        (model / "model-aeon4-mtp.safetensors").write_bytes(b"")
        (model / "tiktoken.model").write_text("x")
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            (model / "tokenizer-compat" / name).write_text("{}")
        cmd = self.launch(LIBERATED="1")
        self.assertEqual(served_name(cmd), "AEON4-35B-A3B-LIBERATED-FP8")
        self.assertIn(f"{raw.resolve()}:{raw.resolve()}:ro", cmd)
        self.assertIn(f"{model.resolve()}:/models/qwen4:ro", cmd)
        self.assertNotIn("--drafter", cmd)


if __name__ == "__main__":
    unittest.main()
