"""Setup script for V2C-CBM."""

from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="v2c-cbm",
    version="0.1.0",
    description="Vision-to-Concept Concept Bottleneck Models",
    author="Abdus Salam (Nahid)",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "v2c-train=scripts.train:main",
            "v2c-evaluate=scripts.evaluate:main",
            "v2c-build-tokenizer=scripts.build_tokenizer:main",
        ]
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)