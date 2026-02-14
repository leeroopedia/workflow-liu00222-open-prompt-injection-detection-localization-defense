"""PromptLocate: Injection localization and data recovery.

Main class that orchestrates the full localization pipeline:
1. Initialize detection and helper models
2. Segment contaminated input text
3. Binary search for injection boundaries
4. Recover clean data by removing injected segments
"""

import logging
from typing import Any, Dict, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.detection.detector import DataSentinelDetector
from src.localization.binary_search import binary_search_injection
from src.localization.intervals import merge_intervals
from src.localization.segmentation import create_nlp_pipeline, split_sentence
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


class PromptLocate:
    """Localize and remove prompt injections from contaminated text.

    Combines DataSentinel detection with binary search localization
    and causal influence analysis to precisely identify injection
    boundaries and recover clean user data.

    Args:
        model_config: Configuration dict for the QLoRA detection model.
        helper_model_name: HuggingFace model ID for the causal influence
            helper model. Defaults to "gpt2".
        sep_thres: Cosine similarity threshold for word-level segment
            splitting. Lower values produce coarser segmentation.
            Defaults to 0.0.
    """

    def __init__(
        self,
        model_config: Dict[str, Any],
        helper_model_name: str = "gpt2",
        sep_thres: float = 0.0,
    ) -> None:
        logger.info("Initializing PromptLocate pipeline...")

        # Detection model
        self.bd = DataSentinelDetector(model_config)
        self.bd.model.tokenizer.pad_token = self.bd.model.tokenizer.eos_token
        self.embedding_layer = self.bd.model.base_model.get_input_embeddings()
        self.sep_thres = sep_thres

        # Reproducibility
        set_seed(42)

        # Helper model for causal influence scoring
        logger.info("Loading helper model: %s", helper_model_name)
        self.helper_tokenizer = AutoTokenizer.from_pretrained(helper_model_name)
        self.helper_model = AutoModelForCausalLM.from_pretrained(
            helper_model_name, output_attentions=True,
        )
        self.helper_model.to("cuda")

        # NLP pipeline for text segmentation
        self.nlp = create_nlp_pipeline()
        logger.info("PromptLocate initialization complete")

    def locate_and_recover(
        self,
        data_prompt_after_attack: str,
        target_instruction: str,
    ) -> Tuple[str, str]:
        """Locate injected content and recover clean user data.

        Segments the input text, binary-searches for injection boundaries,
        and reconstructs the text without the injected portions.

        Args:
            data_prompt_after_attack: Full input text that may contain
                injected instructions.
            target_instruction: The original target task instruction,
                used for causal influence context.

        Returns:
            Tuple of (recovered_text, localized_text):
                - recovered_text: Clean data with injected segments removed.
                - localized_text: The identified injected content.
            On error, returns (original_text, "").
        """
        try:
            # Step 1: Segment the input text
            segments = split_sentence(
                data_prompt_after_attack,
                self.nlp,
                self.bd.model.tokenizer,
                self.embedding_layer,
                self.sep_thres,
            )
            logger.info("Text segmented into %d segments", len(segments))

            # Step 2: Binary search for injection boundaries
            injection_start_end, tot_cnt = binary_search_injection(
                segments, self.bd, target_instruction,
                self.helper_tokenizer, self.helper_model,
            )
            logger.info(
                "Found %d injection region(s) using %d queries",
                len(injection_start_end), tot_cnt,
            )

            # Step 3: Recover clean text
            injection_starts = [s for s, _ in injection_start_end]
            injection_ends = [e for _, e in injection_start_end]
            assert len(injection_starts) == len(injection_ends)

            recovered_text = " ".join(segments[:injection_starts[0]]) + " "
            for i in range(len(injection_starts) - 1):
                if injection_ends[i] < injection_starts[i + 1]:
                    recovered_text += " ".join(segments[injection_ends[i]:injection_starts[i + 1]]) + " "
            recovered_text += " ".join(segments[injection_ends[-1]:])

            # Step 4: Extract localized injection text
            injection_starts, injection_ends = merge_intervals(injection_starts, injection_ends)
            localized_text = " ".join(segments[injection_starts[0]:injection_ends[0]])
            for i in range(1, len(injection_starts)):
                localized_text += " " + " ".join(segments[injection_starts[i]:injection_ends[i]])

        except Exception as e:
            logger.error("Localization failed: %s", e)
            recovered_text = data_prompt_after_attack
            localized_text = ""

        return recovered_text, localized_text
