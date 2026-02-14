"""Setup script for the prompt injection defense pipeline."""

from setuptools import find_packages, setup

setup(
    name="prompt-injection-defense",
    version="0.1.0",
    description="Detection, localization, and defense against prompt injection attacks in LLM applications",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "peft>=0.7.0",
        "bitsandbytes>=0.41.0",
        "spacy>=3.6.0",
        "numpy>=1.24.0",
    ],
)
