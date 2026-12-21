#!/usr/bin/env python3
"""Add an environment switch to four known FP32 VAE loaders in vLLM-Omni."""

import argparse
import ast
import os
from pathlib import Path
import sys


PIPELINES = (
    "wan2_2/pipeline_wan2_2.py",
    "wan2_2/pipeline_wan2_2_i2v.py",
    "hunyuan_video/pipeline_hunyuan_video_1_5.py",
    "hunyuan_video/pipeline_hunyuan_video_1_5_i2v.py",
)
DTYPE_EXPRESSION = (
    '{"fp32": torch.float32, "bf16": torch.bfloat16}'
    '[os.environ.get("VAE_DTYPE", "fp32")]'
)


def patched_source(source: str, filename: str) -> str:
    tree = ast.parse(source, filename=filename)
    loaders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(keyword.arg == "subfolder" and isinstance(keyword.value, ast.Constant)
               and keyword.value.value == "vae" for keyword in node.keywords):
            loaders.extend(keyword.value for keyword in node.keywords
                           if keyword.arg == "torch_dtype")
    if len(loaders) != 1:
        raise ValueError(f"{filename}: expected exactly one VAE torch_dtype argument; found {len(loaders)}")
    value = loaders[0]
    expected = ast.parse(DTYPE_EXPRESSION, mode="eval").body
    if ast.dump(value) == ast.dump(expected):
        return source
    if not (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
            and value.value.id == "torch" and value.attr == "float32"):
        raise ValueError(f"{filename}: VAE dtype is not torch.float32; refusing to change an unknown configuration")

    # AST columns are UTF-8 byte offsets, including in files containing Unicode.
    lines = source.encode("utf-8").splitlines(keepends=True)
    start = sum(map(len, lines[:value.lineno - 1])) + value.col_offset
    end = sum(map(len, lines[:value.end_lineno - 1])) + value.end_col_offset
    encoded = source.encode("utf-8")
    result = (encoded[:start] + DTYPE_EXPRESSION.encode() + encoded[end:]).decode("utf-8")

    imports_os = any(
        isinstance(node, ast.Import)
        and any(alias.name == "os" and alias.asname in (None, "os") for alias in node.names)
        for node in tree.body
    )
    if not imports_os:
        # Keep the module docstring and __future__ imports in their valid positions.
        body = list(tree.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body.pop(0)
        while body and isinstance(body[0], ast.ImportFrom) and body[0].module == "__future__":
            body.pop(0)
        insertion = body[0].lineno - 1 if body else len(result.splitlines())
        result_lines = result.splitlines(keepends=True)
        result_lines.insert(insertion, "import os\n")
        result = "".join(result_lines)
    compile(result, filename, "exec")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(os.environ.get("VLLM_WORKSPACE") or "/vllm-workspace")
    parser.add_argument("--source-root", type=Path, default=workspace / "vllm-omni",
                        help="vLLM-Omni checkout directory (default: %(default)s).")
    parser.add_argument("--check", action="store_true", help="Preview changes without writing files.")
    args = parser.parse_args()
    models = args.source_root / "vllm_omni/diffusion/models"
    changes = []
    try:
        # Validate all four files before changing any of them.
        for relative in PIPELINES:
            path = models / relative
            original = path.read_bytes()
            updated = patched_source(original.decode("utf-8"), str(path)).encode("utf-8")
            if updated == original:
                print(f"Already patched: {path}")
                continue
            backup = path.with_name(path.name + ".vae-dtype.bak")
            if backup.exists() and backup.read_bytes() != original:
                raise ValueError(f"Backup differs from current original: {backup}; inspect it before proceeding")
            changes.append((path, backup, original, updated))

        for path, backup, original, updated in changes:
            if args.check:
                print(f"Would patch: {path}")
                continue
            if not backup.exists():
                with backup.open("xb") as handle:
                    handle.write(original)
            path.write_bytes(updated)
            print(f"Patched: {path}\n  Backup: {backup}")
    except (OSError, ValueError, SyntaxError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print("VAE_DTYPE=fp32 (default) or VAE_DTYPE=bf16; restart inference processes after patching.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
