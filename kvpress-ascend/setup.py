"""Packaging for kvpress-ascend (all metadata here so old pip/setuptools
install chains work; pyproject.toml declares only the build backend).

The ``kvpress_ascend.pth`` file must land at the WHEEL ROOT (site-packages)
so the interpreter auto-imports the package on startup in every vllm process
(API server / engine-core / worker).  setuptools' default build_py copies
package data into ``build_lib/<pkg>/``; we override it to copy ``*.pth`` into
``build_lib`` itself, which then becomes the wheel root.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

_HERE = Path(__file__).resolve().parent


class BuildPyWithPth(build_py):
    def run(self) -> None:
        super().run()
        for pth in _HERE.glob("*.pth"):
            shutil.copy2(pth, Path(self.build_lib) / pth.name)


setup(
    name="kvpress-ascend",
    version="0.3.1",
    description=(
        "kvpress (KV-cache compression: SnapKV/StreamingLLM/H2O/PyramidKV/Knorm/"
        "TOVA/DecodingPress) adapted to vllm-ascend v0.23.0 via runtime "
        "monkeypatch (physical compact route, MTP-safe)"
    ),
    long_description=(_HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    python_requires=">=3.8",
    install_requires=["numpy"],
    packages=find_packages(include=["kvpress_ascend*"]),
    entry_points={
        "vllm.general_plugins": [
            "kvpress_ascend = kvpress_ascend.plugin:plugin",
        ],
    },
    cmdclass={"build_py": BuildPyWithPth},
)
