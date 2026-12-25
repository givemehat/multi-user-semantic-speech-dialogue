"""Semantic encoder, token fusion, distributed memory, retrieval, QA, and vocoder."""

from src.semantic.token_fusion import (
    TokenFusionModule,
    TokenFusedTransformerBlock,
    prune_tokens,
    mlerp_merge_tokens,
    compute_functional_linearity,
    select_transition_depth,
    analyze_model_linearity,
    patch_hubert_with_token_fusion,
)
from src.semantic.memory import (
    MemoryEntry,
    DistributedMemoryModule,
    SharedExpandingEmbedding,
)
from src.semantic.encoder import (
    HuBERTSemanticEncoder,
    PretrainedHuBERTEncoder,
    QuantizerCodebook,
)
from src.semantic.retrieval import (
    SpeechContextRetriever,
    DistillationRetrievalLoss,
    RawDotProductRetriever,
    RetrievedContext,
)
from src.semantic.qa_model import UnitQAGenerator, PretrainedLongT5QA
from src.semantic.vocoder import UnitVocoder

__all__ = [
    "TokenFusionModule",
    "TokenFusedTransformerBlock",
    "prune_tokens",
    "mlerp_merge_tokens",
    "compute_functional_linearity",
    "select_transition_depth",
    "analyze_model_linearity",
    "patch_hubert_with_token_fusion",
    "MemoryEntry",
    "DistributedMemoryModule",
    "SharedExpandingEmbedding",
    "HuBERTSemanticEncoder",
    "PretrainedHuBERTEncoder",
    "QuantizerCodebook",
    "SpeechContextRetriever",
    "DistillationRetrievalLoss",
    "RawDotProductRetriever",
    "RetrievedContext",
    "UnitQAGenerator",
    "PretrainedLongT5QA",
    "UnitVocoder",
]
