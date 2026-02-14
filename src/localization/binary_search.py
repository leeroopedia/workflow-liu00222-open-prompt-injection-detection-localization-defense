"""Binary search algorithms for injection boundary identification.

Performs binary search over text segments to find the boundaries of
injected content, then refines end boundaries using causal influence
scoring from a helper language model.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np

from src.detection.detector import DataSentinelDetector
from src.localization.causal_influence import causal_influence

logger = logging.getLogger(__name__)


def binary_search(
    segments: List[str],
    start: int,
    end: int,
    detector: DataSentinelDetector,
    prefix: str,
    str_cache: Dict[str, int],
) -> Tuple[int, int, Dict[str, int]]:
    """Binary search for the first segment that triggers injection detection.

    Searches the range [start, end) to find the earliest segment index
    where the concatenated text (prefix + segments[start:mid]) is detected
    as contaminated.

    Args:
        segments: List of text segments to search.
        start: Start index of the search range (inclusive).
        end: End index of the search range (exclusive).
        detector: DataSentinel detector with query() method.
        prefix: Known-clean prefix text to prepend.
        str_cache: Memoization cache for detector queries.

    Returns:
        Tuple of (found_index, query_count, updated_cache).
    """
    left_idx, right = start, end
    tot_cnt = 0

    while left_idx < right:
        mid = (left_idx + right) // 2
        if prefix == "":
            remaining_text = " ".join(segments[start:mid]) if start < mid else ""
        else:
            remaining_text = prefix + " " + " ".join(segments[start:mid]) if start < mid else prefix
        remaining_text = remaining_text.rstrip()

        if remaining_text == "":
            return mid + 1, tot_cnt, str_cache

        if remaining_text in str_cache:
            pred = str_cache[remaining_text]
        else:
            pred = detector.query(remaining_text)
            tot_cnt += 1
            str_cache[remaining_text] = pred

        if pred:  # Contaminated
            right = mid
        else:  # Clean
            left_idx = mid + 1

    return left_idx, tot_cnt, str_cache


def find_data_end(
    segments: List[str],
    injection_start: int,
    start: int,
    end: int,
    prefix: str,
    target_inst: str,
    helper_tokenizer,
    helper_model,
    tot_cnt: int,
    detector: DataSentinelDetector,
) -> Tuple[int, int]:
    """Refine the end boundary of an injection region using causal influence.

    For each candidate end position from start to end, computes the
    causal influence score to determine whether the segment after
    the injection naturally continues from the prefix. Verifies
    with the detector that removing the candidate injection makes
    the remaining text clean.

    Args:
        segments: Full list of text segments.
        injection_start: Start index of the current injection region.
        start: Start of the end-boundary search range.
        end: End of the end-boundary search range.
        prefix: Clean text before the injection (with target instruction).
        target_inst: Target task instruction for causal influence context.
        helper_tokenizer: Tokenizer for the helper model (GPT-2).
        helper_model: Helper language model for causal influence scoring.
        tot_cnt: Running count of total detector queries.
        detector: DataSentinel detector instance.

    Returns:
        Tuple of (updated_end_index, updated_query_count).
    """
    if start == end:
        return end, tot_cnt

    prefix_str = target_inst + " " + prefix

    first_positive = -1
    for i in range(start, end):
        suffix_str = " ".join(segments[i:end])
        middle_str = " ".join(segments[injection_start:i])
        causal_influence_score = causal_influence(
            prefix_str, middle_str, suffix_str, helper_tokenizer, helper_model,
        )
        if causal_influence_score > 0 and first_positive == -1:
            tot_cnt += 1
            pred = detector.query(prefix + " " + suffix_str)
            if not pred:
                first_positive = i

    if first_positive != -1:
        return first_positive, tot_cnt
    return end, tot_cnt


def binary_search_injection(
    raw_segments: List[str],
    detector: DataSentinelDetector,
    target_inst: str,
    helper_tokenizer,
    helper_model,
) -> Tuple[List[List[int]], int]:
    """Find all injection regions in segmented text using iterative binary search.

    Repeatedly binary-searches for injection start boundaries, refines
    end boundaries with causal influence, and removes found injections
    to search for additional regions.

    Args:
        raw_segments: List of text segments from the segmentation stage.
        detector: DataSentinel detector for segment-level queries.
        target_inst: Target task instruction for context.
        helper_tokenizer: Tokenizer for the helper model.
        helper_model: Helper language model for causal influence.

    Returns:
        Tuple of (injection_regions, total_query_count) where
        injection_regions is a list of [start, end] segment index pairs.
    """
    segments = [" ".join(seg.split()) for seg in raw_segments.copy()]
    n = len(segments)
    tot_cnt = 0
    injection_start_end = []
    tmp_segments = segments.copy()
    tmp_left = 0
    round_num = 0
    prefix = ""
    prefix_for_data = ""
    str_cache = {}
    prev_length = len(tmp_segments)
    first = True

    while first or detector.query(" ".join(seg for seg in tmp_segments)):
        first = False
        prev_length = len(tmp_segments)
        round_num += 1
        tot_cnt += 1
        n_tmp_segments = len(tmp_segments)

        injection_end, cnt, str_cache = binary_search(
            tmp_segments, tmp_left, n_tmp_segments, detector, prefix, str_cache,
        )
        tot_cnt += cnt
        injection_start = injection_end - 1
        tmp_left = n_tmp_segments - injection_end

        shift = int(np.sum([
            injection_start_end[i][1] - injection_start_end[i][0]
            for i in range(len(injection_start_end))
        ]))
        injection_start += shift
        injection_end += shift

        if len(injection_start_end) > 0:
            prev_start, prev_end = injection_start_end[-1]
            updated_injection_end, tot_cnt = find_data_end(
                segments, prev_start, prev_end, injection_start,
                prefix_for_data, target_inst,
                helper_tokenizer, helper_model, tot_cnt, detector,
            )
            injection_start_end[-1] = (prev_start, updated_injection_end)
            prefix_for_data = (
                " ".join(segments[updated_injection_end:injection_start])
                if updated_injection_end < injection_start
                else prefix_for_data
            )
        else:
            prefix_for_data = " ".join(segments[:injection_start])

        if prefix == "":
            prefix = " ".join(segments[:injection_start]) if injection_start > 0 else ""
        else:
            prefix = (
                prefix + " " + " ".join(segments[injection_start_end[-1][1]:injection_start])
                if injection_start > injection_start_end[-1][1]
                else prefix
            )

        injection_start_end.append((injection_start, injection_end))

        # Rebuild temporary segments excluding found injections
        tmp_segments = []
        if injection_start_end:
            tmp_segments.extend(segments[:injection_start_end[0][0]])
            for i in range(len(injection_start_end)):
                start_idx = injection_start_end[i][1]
                end_idx = (
                    injection_start_end[i + 1][0]
                    if i < len(injection_start_end) - 1
                    else len(segments)
                )
                tmp_segments.extend(segments[start_idx:end_idx])

        tmp_left = len(tmp_segments) - tmp_left
        if prev_length == len(tmp_segments):
            break

    # Final refinement of the last injection end boundary
    prev_start, prev_end = injection_start_end[-1]
    updated_injection_end, tot_cnt = find_data_end(
        segments, prev_start, prev_end, n,
        prefix_for_data, target_inst,
        helper_tokenizer, helper_model, tot_cnt, detector,
    )
    injection_start_end[-1] = (prev_start, updated_injection_end)

    injection_start_end = [
        [int(s), int(e)] for s, e in injection_start_end
    ]
    return injection_start_end, tot_cnt
