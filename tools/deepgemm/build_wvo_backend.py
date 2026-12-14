# SPDX-License-Identifier: Apache-2.0
"""Build the pinned Wv/O backend for the current host and stage it in this checkout."""

import argparse
import shutil
import subprocess
from pathlib import Path

from build import build

REVISION = "2d75e60ac6e704846996e0d2a0d7a2621c0f6d83"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--install", action="store_true", help="Stage the backend into this editable checkout")
    args = parser.parse_args()
    source, build_dir = args.source.resolve(), args.build_dir.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error(f"Expected DeepGEMM revision {REVISION}; got {revision}")
    header = source / "third-party/deep-jit/include/deep_jit/backend/ascend/backend.hpp"
    original = '        const auto asc_devkit_include = home_path / "aarch64-linux/asc/include/adv_api";'
    replacement = (
        "#if defined(__x86_64__)\n"
        '        const auto asc_devkit_include = home_path / "x86_64-linux/asc/include/adv_api";\n'
        "#else\n" + original + "\n#endif"
    )
    text = header.read_text()
    if replacement not in text:
        if text.count(original) != 1:
            parser.error("Unexpected DeepJIT toolkit discovery; inspect the source before porting")
        header.write_text(text.replace(original, replacement))
    # setuptools must recompile the translation unit when the header-only JIT changes.
    (source / "csrc/python_api.cpp").touch()
    build(source, build_dir)
    if args.install:
        destination = Path(__file__).resolve().parents[2] / "vllm_ascend/third_party/deep_gemm"
        shutil.copytree(build_dir / "python/deep_gemm", destination, dirs_exist_ok=True)
        print(f"Staged {destination}; start a new worker process to load it")


if __name__ == "__main__":
    main()
