"""Packaging for SqueezeAttention-ascend (all metadata here for old
pip/setuptools compatibility; same .pth-to-wheel-root trick)."""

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
    name="SqueezeAttention-ascend",
    version="0.3.0",
    description=(
        "SqueezeAttention (per-layer importance -> KMeans(3) -> per-layer KV "
        "budgets -> streaming sink+recent drop) adapted to vllm-ascend v0.23.0 "
        "via runtime monkeypatch (physical compact route, MTP-safe)"
    ),
    long_description=(_HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    python_requires=">=3.8",
    install_requires=["numpy"],
    packages=find_packages(include=["squeezeattention_ascend*"]),
    entry_points={
        "vllm.general_plugins": [
            "squeezeattention_ascend = squeezeattention_ascend.plugin:plugin",
        ],
    },
    cmdclass={"build_py": BuildPyWithPth},
)
