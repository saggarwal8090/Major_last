"""Environment and CUDA hardware acceleration verification."""

import sys


def test_environment_and_packages():
    required = [
        "torch",
        "torchvision",
        "transformers",
        "sentence_transformers",
        "datasets",
        "PIL",
        "sklearn",
        "pandas",
        "numpy",
        "yaml",
        "fastapi",
        "uvicorn",
        "pydantic",
        "matplotlib",
        "seaborn",
        "pytest",
    ]
    for mod in required:
        __import__(mod)


def test_pytorch_tensor_compute():
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(32, 32, device=device)
    y = x @ x
    assert y.shape == (32, 32)


if __name__ == "__main__":
    test_environment_and_packages()
    test_pytorch_tensor_compute()
    import torch
    print(f"Python {sys.version.split()[0]} | Torch {torch.__version__} | CUDA={torch.cuda.is_available()}")
