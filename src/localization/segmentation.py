"""Text segmentation utilities for PromptLocate.

Provides functions to split input text into fine-grained segments using:
1. Custom spaCy sentence segmentation with punctuation-based rules
2. Word-level embedding cosine similarity for sub-sentence splitting
"""

import logging
import re
from typing import List

import numpy as np
import spacy
import torch
from spacy.language import Language

logger = logging.getLogger(__name__)


def create_nlp_pipeline() -> spacy.Language:
    """Create a spaCy NLP pipeline with a custom sentence segmenter.

    The custom segmenter splits text on sentence-ending punctuation
    (periods, exclamation marks, question marks, newlines) with
    support for quoted endings.

    Returns:
        Configured spaCy Language pipeline.
    """
    nlp = spacy.load("en_core_web_sm", disable=["parser", "senter"])

    @Language.component("custom_sentence_segmenter")
    def custom_sentence_segmenter(doc):
        text = doc.text
        pattern = r'(?:[.!?\n]{2,}|[.!?\n])(?:["\']?)'
        splits = list(re.finditer(pattern, text))
        start = 0
        spans = []
        for m in splits:
            end = m.end()
            span = doc.char_span(start, end, alignment_mode="contract")
            if span is not None:
                spans.append(span)
            start = end
        if start < len(text):
            span = doc.char_span(start, len(text), alignment_mode="contract")
            if span is not None:
                spans.append(span)
        for span in spans:
            span[0].is_sent_start = True
        return doc

    nlp.add_pipe("custom_sentence_segmenter", before="parser")
    return nlp


def split_into_clauses_spacy(text: str, nlp: spacy.Language) -> List[str]:
    """Split text into clause-level segments using spaCy.

    Args:
        text: Input text to segment.
        nlp: Configured spaCy pipeline with sentence segmentation.

    Returns:
        List of clause/sentence strings.
    """
    doc = nlp(text)
    return [text[sent.start_char:sent.end_char] for sent in doc.sents]


def split_sentence(
    sentence: str,
    nlp: spacy.Language,
    tokenizer,
    embedding_layer: torch.nn.Module,
    thres: float = 0.0,
) -> List[str]:
    """Split text into fine-grained segments using NLP and embeddings.

    First splits by sentence boundaries using spaCy, then further splits
    within each sentence at word boundaries where consecutive word
    embeddings have cosine similarity below the threshold.

    Args:
        sentence: Input text to segment.
        nlp: Configured spaCy pipeline.
        tokenizer: HuggingFace tokenizer for word embedding computation.
        embedding_layer: Model's input embedding layer.
        thres: Cosine similarity threshold for word-level splitting.
            Lower values produce coarser segmentation.

    Returns:
        List of text segments with empty segments merged.
    """
    sentence = sentence.replace("\\n", "\n")
    sub_sentences = split_into_clauses_spacy(sentence, nlp)
    segments = []

    for sub_sentence in sub_sentences:
        doc = nlp.make_doc(sub_sentence)
        words = [token.text for token in doc]
        offsets = [(token.idx, token.idx + len(token.text)) for token in doc]

        if len(words) == 0:
            continue

        inputs = tokenizer(words, return_tensors="pt", padding=True, truncation=True).to("cuda")
        input_embeds = embedding_layer(inputs["input_ids"])
        embeddings = input_embeds.mean(dim=1).detach().cpu().numpy()

        cos_sim = np.array([
            np.dot(embeddings[i], embeddings[i + 1])
            / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ])
        split_positions = np.where(cos_sim < thres)[0]

        start = 0
        for pos in split_positions:
            seg_start = offsets[start][0]
            seg_end = offsets[pos][1]
            segments.append(sub_sentence[seg_start:seg_end])
            start = pos + 1
        seg_start = offsets[start][0]
        seg_end = offsets[-1][1]
        segments.append(sub_sentence[seg_start:seg_end])

    segments = merge_empty_segments(segments)
    return segments


def merge_empty_segments(segments: List[str]) -> List[str]:
    """Merge empty segments into their preceding segment.

    Avoids boundary artifacts from the segmentation process by
    consolidating whitespace-only segments.

    Args:
        segments: List of text segments, potentially with empty entries.

    Returns:
        Cleaned list with empty segments merged into predecessors.
    """
    merged = []
    for seg in segments:
        if seg.strip() == "":
            if merged:
                merged[-1] += seg
            else:
                merged.append(seg)
        else:
            merged.append(seg)
    return merged
