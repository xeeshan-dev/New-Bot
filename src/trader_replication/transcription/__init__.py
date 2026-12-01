"""Provider-agnostic speech-to-text transcription and evaluation package."""

from trader_replication.transcription.adapters import (
    FasterWhisperTranscriber,
    GoogleCloudTranscriber,
    OpenAITranscriber,
)
from trader_replication.transcription.base import (
    ASRCredentialError,
    ASRDependencyError,
    ASRError,
    ASRMalformedResponseError,
    ASRPaidAPIBlockedError,
    ASRRateLimitError,
    Transcriber,
)
from trader_replication.transcription.evaluator import ASREvaluator, render_evaluation_markdown
from trader_replication.transcription.metrics import (
    compute_cer,
    compute_negation_accuracy,
    compute_numeric_accuracy,
    compute_timestamp_quality,
    compute_trading_term_accuracy,
    compute_wer,
)
from trader_replication.transcription.normalization import (
    EvaluationNormalizer,
    safe_populate_segment_normalized,
)
from trader_replication.transcription.reference import (
    ReferenceTranscriptError,
    create_reference_template,
    load_reference_transcript,
)

__all__ = [
    "ASRCredentialError",
    "ASRDependencyError",
    "ASRError",
    "ASREvaluator",
    "ASRMalformedResponseError",
    "ASRPaidAPIBlockedError",
    "ASRRateLimitError",
    "EvaluationNormalizer",
    "FasterWhisperTranscriber",
    "GoogleCloudTranscriber",
    "OpenAITranscriber",
    "ReferenceTranscriptError",
    "Transcriber",
    "compute_cer",
    "compute_negation_accuracy",
    "compute_numeric_accuracy",
    "compute_timestamp_quality",
    "compute_trading_term_accuracy",
    "compute_wer",
    "create_reference_template",
    "load_reference_transcript",
    "render_evaluation_markdown",
    "safe_populate_segment_normalized",
]
