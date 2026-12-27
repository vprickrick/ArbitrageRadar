"""Phase 2: Multimodal Format Deconstructor, Clustering, and Snapshot Updater."""

from src.analyzer.clustering import (
    EmbeddingProvider,
    EmbeddingProviderError,
    FormatClusterer,
    OpenAICompatibleEmbeddingProvider,
    compute_taxonomy_similarity,
    cosine_similarity,
    normalize_archetype_slug,
)
from src.analyzer.llm_client import (
    LLMClientError,
    MultimodalLLMClient,
    OpenAICompatibleMultimodalClient,
    build_openai_chat_payload,
)
from src.analyzer.media import (
    DownloadedMediaExtractor,
    FFmpegMediaExtractor,
    MediaExtractionError,
    MediaExtractor,
    StaticMediaExtractor,
    TranscriptProvider,
    parse_subtitle_text,
)
from src.analyzer.prompts import (
    SYSTEM_PROMPT,
    build_analysis_messages,
    escape_untrusted_text,
)
from src.analyzer.schemas import (
    SILENT_AUDIO_TRANSCRIPT,
    AnalysisBatchSummary,
    ExtractedMedia,
    FormatAnalysisRequest,
    FormatAnalysisResult,
    FormatClusterMatch,
    Hook0To3s,
    KeyFrame,
    MalformedLLMResponseError,
    VideoAnalysisOutcome,
    VideoClip,
    parse_format_analysis_response,
)
from src.analyzer.snapshots import recompute_format_snapshots
from src.analyzer.worker import (
    FormatAnalyzerWorker,
    IneligibleVideoError,
    run_analysis_batch,
)

__all__ = [
    "AnalysisBatchSummary",
    "DownloadedMediaExtractor",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "ExtractedMedia",
    "FFmpegMediaExtractor",
    "FormatAnalysisRequest",
    "FormatAnalysisResult",
    "FormatAnalyzerWorker",
    "FormatClusterMatch",
    "FormatClusterer",
    "Hook0To3s",
    "IneligibleVideoError",
    "KeyFrame",
    "LLMClientError",
    "MalformedLLMResponseError",
    "MediaExtractionError",
    "MediaExtractor",
    "MultimodalLLMClient",
    "OpenAICompatibleEmbeddingProvider",
    "OpenAICompatibleMultimodalClient",
    "SILENT_AUDIO_TRANSCRIPT",
    "SYSTEM_PROMPT",
    "StaticMediaExtractor",
    "TranscriptProvider",
    "VideoAnalysisOutcome",
    "VideoClip",
    "build_analysis_messages",
    "build_openai_chat_payload",
    "compute_taxonomy_similarity",
    "cosine_similarity",
    "escape_untrusted_text",
    "normalize_archetype_slug",
    "parse_format_analysis_response",
    "parse_subtitle_text",
    "recompute_format_snapshots",
    "run_analysis_batch",
]
