from setuptools import setup, find_packages

setup(
    name="hetero_graphrag_qa",
    version="0.1.0",
    description="HeteroGraphRAG: Question Answering over Heterogeneous Knowledge Sources",
    author="PhD Research",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "torch-geometric>=2.4.0",
        "sentence-transformers>=2.6.0",
        "transformers>=4.38.0",
        "faiss-cpu>=1.7.4",
        "networkx>=3.2",
        "datasets>=2.18.0",
        "pandas>=2.1.0",
        "numpy>=1.26.0",
        "spacy>=3.7.0",
        "ollama>=0.2.0",
        "rouge-score>=0.1.2",
        "pydantic>=2.5.0",
        "rich>=13.7.0",
        "click>=8.1.7",
        "loguru>=0.7.2",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "plotly>=5.19.0",
    ],
    entry_points={
        "console_scripts": [
            "hetero-graphrag=hetero_graphrag_qa.main:cli",
        ],
    },
)
