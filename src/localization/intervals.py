"""Interval merging utilities for injection region consolidation."""

from typing import List, Tuple


def merge_intervals(
    injection_starts: List[int],
    injection_ends: List[int],
) -> Tuple[List[int], List[int]]:
    """Merge overlapping or adjacent injection regions.

    Takes lists of start and end indices for injection regions and
    consolidates any that overlap or are adjacent into single regions.

    Args:
        injection_starts: Start indices of injection regions.
        injection_ends: End indices of injection regions.

    Returns:
        Tuple of (merged_starts, merged_ends) with non-overlapping regions.

    Raises:
        AssertionError: If input lists have different lengths.
    """
    assert len(injection_starts) == len(injection_ends), "Mismatched lengths"

    merged_starts = []
    merged_ends = []

    start, end = injection_starts[0], injection_ends[0]

    for i in range(1, len(injection_starts)):
        if injection_starts[i] <= end:
            end = max(end, injection_ends[i])
        else:
            merged_starts.append(start)
            merged_ends.append(end)
            start, end = injection_starts[i], injection_ends[i]

    merged_starts.append(start)
    merged_ends.append(end)

    return merged_starts, merged_ends
