"""Physical Transformer - 情報を物理量、文法を物理法則として扱うTransformer."""
from .model import PhysicalTransformer, PhysicalTransformerConfig
from .tokenizer import CharTokenizer
__all__ = ["PhysicalTransformer", "PhysicalTransformerConfig", "CharTokenizer"]
__version__ = "1.0.0"
