"""
Setup script for DACS (Dynamics-Aware Coreset Selection).
"""

from setuptools import setup, find_packages

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="dacs",
    version="0.1.0",
    description="Dynamics-Aware Coreset Selection for Efficient VLA Pre-training",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "dacs-train=scripts.train_proxy:main",
            "dacs-score=scripts.score_dataset:main",
            "dacs-phase1=scripts.run_phase1:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
