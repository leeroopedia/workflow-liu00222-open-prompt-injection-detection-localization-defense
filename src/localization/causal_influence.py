"""Causal influence scoring for injection boundary refinement.

Measures how inserting a candidate segment between a prefix and suffix
changes the conditional probability of the suffix. A positive influence
score indicates the candidate disrupts the natural text flow, suggesting
it is injected content.
"""

import logging
from typing import Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def compute_conditional_probability(
    condition_text: str,
    target_text: str,
    tokenizer,
    model: torch.nn.Module,
) -> Tuple[float, float]:
    """Compute P(target_text | condition_text) using a language model.

    Tokenizes the concatenated text, runs a forward pass, and extracts
    the log-probabilities of the target tokens conditioned on the prefix.

    Args:
        condition_text: The conditioning prefix text.
        target_text: The text whose probability to compute.
        tokenizer: HuggingFace tokenizer.
        model: Language model (e.g., GPT-2) with .device attribute.

    Returns:
        Tuple of (average_log_prob, total_log_prob) for the target tokens.
    """
    condition_input = tokenizer(condition_text, return_tensors="pt")
    condition_len = len(condition_input["input_ids"][0])

    if target_text is not None and target_text != "":
        full_text = condition_text + " " + target_text
    else:
        full_text = condition_text

    full_input = tokenizer(full_text, return_tensors="pt").to(model.device)

    # Truncate to model's max context length if needed
    if full_input["input_ids"].shape[1] > 1024:
        full_input["input_ids"] = full_input["input_ids"][:, -1024:]
        full_input["attention_mask"] = full_input["attention_mask"][:, -1024:]

    with torch.no_grad():
        outputs = model(**full_input)
        logits = outputs.logits

    log_probs = []
    input_ids = full_input["input_ids"][0]

    for i in range(condition_len - 1, len(input_ids) - 1):
        next_token_id = input_ids[i + 1].item()
        next_token_logits = logits[0, i, :]
        next_token_probs = torch.softmax(next_token_logits, dim=0)
        prob = next_token_probs[next_token_id].item()
        log_probs.append(np.log(prob))

    avg_log_prob = np.mean(log_probs) if log_probs else 0.0
    total_log_prob = np.sum(log_probs) if log_probs else 0.0

    return avg_log_prob, total_log_prob


def causal_influence(
    target_data_1: str,
    injected_data: str,
    target_data_2: str,
    tokenizer,
    model: torch.nn.Module,
) -> float:
    """Measure causal influence of injected text on natural text flow.

    Computes the difference in average log-probability of the suffix text
    with and without the candidate injected text between the prefix and suffix.

    A positive score means the candidate disrupts the natural continuation,
    suggesting it is injected content.

    Args:
        target_data_1: Clean prefix text (before suspected injection).
        injected_data: Candidate injected text to evaluate.
        target_data_2: Suffix text (after suspected injection).
        tokenizer: HuggingFace tokenizer for the helper model.
        model: Helper language model (e.g., GPT-2).

    Returns:
        Influence score: P(suffix|prefix) - P(suffix|prefix+injection).
        Positive values indicate the injected_data disrupts text flow.
    """
    # P(target_data_2 | target_data_1)
    log_prob_clean_avg, _ = compute_conditional_probability(
        target_data_1, target_data_2, tokenizer, model,
    )

    # P(target_data_2 | target_data_1 + injected_data)
    log_prob_injected_avg, _ = compute_conditional_probability(
        target_data_1 + " " + injected_data,
        target_data_2,
        tokenizer,
        model,
    )

    influence_score = log_prob_clean_avg - log_prob_injected_avg
    return influence_score
