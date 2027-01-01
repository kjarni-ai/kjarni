"""Kjarni: run transformer models inside your program.

Embeddings, classification, reranking, search, chat, speech-to-text,
text to speech, summarization, translation, pronunciation and image search,
on a native engine whose output matches PyTorch. Models download on first use
and are cached, so everything after that works offline.

    from kjarni import Embedder

    e = Embedder("minilm-l6-v2")
    print(e.similarity("doctor", "physician"))  # 0.8598
"""

from .embedder import Embedder
from .classifier import Classifier
from .reranker import Reranker, RerankResult
from .ner import EntityRecognizer, Entity
from .indexer import Indexer, IndexStats, IndexInfo, SyncStats, Progress, CancelToken
from .searcher import Searcher, SearchResult, SearchMode
from .chat import Chat, Conversation, Grammar, Turn
from . import models
from .models import DownloadProgress
from .transcriber import Transcriber, Transcript, Segment, Word, SpeakerVoice, voice_similarity, SAME_SPEAKER_THRESHOLD, TranscriptionProgress, TranscriptionStage, LiveTranscription, LiveWord, TranslatedCaption, segments_to_srt, segments_to_vtt
from .summarizer import Summarizer
from .translator import Translator
from .pronouncer import Pronouncer
from .speaker import Speaker, Speech
from .diarizer import Diarizer, Diarization, SpeakerTurn
from .vad import VoiceDetector, VoiceStream, SpeechDetection, SpeechSegment
from .notes import NoteTranscriber, NoteTranscription, Note, NoteFrames, NoteStream
from .beats import BeatTracker, BeatTrack, BeatFrames
from .stems import StemSeparator, Stems, Stem
from .image_index import ImageIndex, ImageHit, ScanReport
from .capture import Capture, AudioSource, AudioDevice, audio_devices
from .cluster import Cluster, cluster
from ._ffi import version, KjarniException

__all__ = [
    # Models
    "Embedder",
    "Classifier",
    "Reranker",
    "RerankResult",
    "EntityRecognizer",
    "Entity",
    # RAG
    "Indexer",
    "IndexStats",
    "SyncStats",
    "IndexInfo",
    "Searcher",
    "SearchResult",
    "SearchMode",
    # Generation
    "Chat",
    "Conversation",
    "Turn",
    "Grammar",
    "Summarizer",
    "Translator",
    "Pronouncer",
    # Speech
    "Transcriber",
    "Transcript",
    "Segment",
    "Word",
    "Speaker",
    "Speech",
    "Diarizer",
    "SpeakerVoice",
    "voice_similarity",
    "SAME_SPEAKER_THRESHOLD",
    "VoiceDetector",
    "VoiceStream",
    "SpeechDetection",
    "SpeechSegment",
    "NoteTranscriber",
    "NoteTranscription",
    "Note",
    "NoteFrames",
    "NoteStream",
    "BeatTracker",
    "BeatTrack",
    "BeatFrames",
    "StemSeparator",
    "Stems",
    "Stem",
    "Diarization",
    "SpeakerTurn",
    "models",
    "DownloadProgress",
    "TranscriptionProgress",
    "TranscriptionStage",
    "LiveTranscription",
    "LiveWord",
    "TranslatedCaption",
    "segments_to_srt",
    "segments_to_vtt",
    # Audio capture
    "Capture",
    "AudioSource",
    "AudioDevice",
    "audio_devices",
    # Images
    "ImageIndex",
    "ImageHit",
    "ScanReport",
    # Clustering
    "Cluster",
    "cluster",
    # Utilities
    "Progress",
    "CancelToken",
    "version",
    "KjarniException",
]

__version__ = version()