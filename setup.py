from setuptools import setup

setup(
    name="deeplib",
    version="0.1",
    packages=["deeplib"],
    install_requires=[
        "torch",
        "torchvision",
        "pandas",
        "ipykernel",
        "matplotlib",
        "scikit-learn",
        "graphviz",
        "ipython",
        "numpy",
        "scipy",
        "Pillow",
        "poutyne",
        "einops",
        "transformers[torch]",
        "lightning",
        "torchshow",
        "torchinfo",
        "wandb",
        "nbformat",
    ],
)
