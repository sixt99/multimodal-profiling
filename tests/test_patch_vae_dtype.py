import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmark import patch_vae_dtype as patcher


SOURCE = '''"""Pipeline fixture."""
from __future__ import annotations
import torch
# Leave text encoder precision alone.
text = load(subfolder="text_encoder", torch_dtype=torch.float32)
vae = load(subfolder="vae", torch_dtype=torch.float32)
'''


class PatchVaeDtypeTests(unittest.TestCase):
    def test_only_vae_argument_changes_and_patch_is_idempotent(self):
        result = patcher.patched_source(SOURCE, "fixture.py")
        self.assertIn('text = load(subfolder="text_encoder", torch_dtype=torch.float32)', result)
        self.assertIn("import os\n", result)
        self.assertIn(patcher.DTYPE_EXPRESSION, result)
        self.assertEqual(patcher.patched_source(result, "fixture.py"), result)
        compile(result, "fixture.py", "exec")

    def test_existing_os_import_is_preserved(self):
        source = SOURCE.replace("import torch", "import os\nimport torch")
        self.assertEqual(patcher.patched_source(source, "fixture.py").count("import os\n"), 1)

    def test_default_and_fp32_resolve_to_original_argument(self):
        import ast
        from types import SimpleNamespace
        fake_torch = SimpleNamespace(float32=object(), bfloat16=object())
        for setting, expected in (({}, fake_torch.float32), ({"VAE_DTYPE": "fp32"}, fake_torch.float32),
                                  ({"VAE_DTYPE": "bf16"}, fake_torch.bfloat16)):
            result = eval(compile(ast.parse(patcher.DTYPE_EXPRESSION, mode="eval"), "dtype", "eval"),
                          {"torch": fake_torch, "os": SimpleNamespace(environ=setting)})
            self.assertIs(result, expected)

    def test_check_backup_and_refusal_before_any_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = [root / "vllm_omni/diffusion/models" / relative for relative in patcher.PIPELINES]
            for file in files:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(SOURCE)

            def run(*flags):
                with patch.object(sys, "argv", ["patch", "--source-root", str(root), *flags]), \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    return patcher.main()

            self.assertEqual(run("--check"), 0)
            self.assertTrue(all(file.read_text() == SOURCE for file in files))
            files[-1].write_text(SOURCE.replace('subfolder="vae", torch_dtype=torch.float32',
                                                'subfolder="vae", torch_dtype=torch.float16'))
            self.assertEqual(run(), 1)
            self.assertEqual(files[0].read_text(), SOURCE)
            files[-1].write_text(SOURCE)
            self.assertEqual(run(), 0)
            self.assertEqual(run(), 0)
            for file in files:
                self.assertEqual(file.with_name(file.name + ".vae-dtype.bak").read_text(), SOURCE)
                self.assertIn(patcher.DTYPE_EXPRESSION, file.read_text())


if __name__ == "__main__":
    unittest.main()
