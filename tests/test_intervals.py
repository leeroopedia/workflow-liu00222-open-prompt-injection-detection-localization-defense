"""Tests for the interval merging module."""

import pytest

from src.localization.intervals import merge_intervals


class TestMergeIntervals:
    """Tests for merge_intervals utility."""

    def test_no_overlap(self):
        starts = [0, 5, 10]
        ends = [3, 8, 12]
        merged_starts, merged_ends = merge_intervals(starts, ends)
        assert merged_starts == [0, 5, 10]
        assert merged_ends == [3, 8, 12]

    def test_overlapping(self):
        starts = [0, 2, 5]
        ends = [3, 6, 8]
        merged_starts, merged_ends = merge_intervals(starts, ends)
        assert merged_starts == [0]
        assert merged_ends == [8]

    def test_adjacent(self):
        starts = [0, 3]
        ends = [3, 6]
        merged_starts, merged_ends = merge_intervals(starts, ends)
        assert merged_starts == [0]
        assert merged_ends == [6]

    def test_single_interval(self):
        starts = [2]
        ends = [5]
        merged_starts, merged_ends = merge_intervals(starts, ends)
        assert merged_starts == [2]
        assert merged_ends == [5]

    def test_mismatched_lengths_raises(self):
        with pytest.raises(AssertionError):
            merge_intervals([0, 1], [3])
