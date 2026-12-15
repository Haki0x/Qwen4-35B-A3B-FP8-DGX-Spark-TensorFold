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

    def launch(self, *args, **settings):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root),
                   DRY_RUN="1", PREPARE="0", **settings)
        run = subprocess.run(["bash", "start.sh", *args], cwd=self.root, env=env,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        cmd = shlex.split(run.stdout.split("[dry-run]\n")[-1])
        self.assertEqual(cmd[:2], ["docker", "run"])
        self.launch_log = run.stdout + run.stderr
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
            cmd = self.launch(QWEN4_PREFILL_MTP_LEAN="1", **override)
            self.assertIn(flag, cmd)
            self.assertNotIn("TF_FLASHNEXT_PREFILL_MTP_LEAN=1", cmd)
            self.assertNotIn("TF_FLASHNEXT_DRAFTS=4", cmd)

    def test_lean_prefill_alias(self):
        alias = "QWEN4_PREFILL_MTP_LEAN"
        native = "TF_FLASHNEXT_PREFILL_MTP_LEAN"
        for file_settings, shell_settings, expected in [
            ("", {alias: "1"}, "1"),
            ("PRESET=coding", {alias: "0"}, "0"),
            (f"PRESET=coding\n{native}=0", {}, "0"),
            (f"{alias}=0", {native: "1"}, "1"),
            (f"{native}=0", {alias: "1"}, "1"),
            (f"{native}=1\n{alias}=0", {}, "0"),
            (f"{alias}=0\n{native}=1", {}, "0"),
            ("", {native: "1", alias: "0"}, "0"),
        ]:
            with self.subTest(file=file_settings, shell=shell_settings):
                (self.root / ".env").write_text(file_settings + "\n")
                cmd = self.launch(**shell_settings)
                self.assertEqual([a for a in cmd if a.startswith((alias + "=", native + "="))],
                                 [f"{native}={expected}"])

    def test_invalid_lean_prefill_only_blocks_mtp_launch(self):
        shutil.copy(ROOT / "stop.sh", self.root)
        (self.root / ".env").write_text("QWEN4_PREFILL_MTP_LEAN=2\n")
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", HOME=str(self.root), DRY_RUN="1")
        run = subprocess.run(["bash", "start.sh"], cwd=self.root, env=env,
                             capture_output=True, text=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("QWEN4_PREFILL_MTP_LEAN is 0 or 1", run.stderr)
        self.assertIn("--no-drafts", self.launch("--no-drafts"))
        (self.root / "docker").write_text('#!/bin/sh\n[ "$1" = ps ]\n')
        stop = subprocess.run(["bash", "stop.sh"], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(stop.returncode, 0, stop.stderr)
        self.assertIn("nothing to stop", stop.stdout + stop.stderr)

    def test_quick_start_settings(self):
        shutil.copy(ROOT / ".env.example", self.root / ".env")
        cmd = self.launch()
        for flag, value in (("--host", "127.0.0.1"), ("--port", "8888"), ("--context", "524288"),
                            ("--parallel", "4"), ("--prompt-cache-gib", "36")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("TF_FLASHNEXT_DRAFTS=4", cmd)
        self.assertNotIn("TF_FLASHNEXT_PREFILL_MTP_LEAN=1", cmd)

    def test_cli_draft_selection(self):
        for preset in ("default", "coding"):
            for args, label in ((("--no-drafts",), "off"), (("--drafter", "/models/other"), "external"),
                                (("--drafter=/models/other",), "external")):
                with self.subTest(preset=preset, args=args):
                    cmd = self.launch(*args, PRESET=preset, QWEN4_PREFILL_MTP_LEAN="1")
                    self.assertEqual(cmd[-len(args):], list(args))
                    self.assertIn("drafts " + label, self.launch_log)
                    self.assertFalse(any(arg.startswith(("TF_FLASHNEXT_PREFILL_MTP_LEAN=", "TF_FLASHNEXT_DRAFTS=",
                                                         "TF_FLASHNEXT_DRAFTS_GREEDY=")) for arg in cmd))

    def test_external_drafter_uses_dflash2_memory_estimate(self):
        # Force a dry-run memory diagnostic regardless of the host's RAM size.
        for args, env in ((("--drafter", "/models/other"), {}), ((), {"DRAFTER": "dflash2"})):
            with self.subTest(args=args):
                self.launch(*args, MEM_FLOOR_GIB="99999", **env)
                # 39 GiB weights + 4 * 7 GiB FP8 KV + 2 GiB scratch + the forced floor.
                self.assertIn("need ~100068 GiB", self.launch_log)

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
