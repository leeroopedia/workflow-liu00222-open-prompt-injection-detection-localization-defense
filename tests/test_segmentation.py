"""Tests for the text segmentation module."""

import pytest

from src.localization.segmentation import merge_empty_segments


class TestMergeEmptySegments:
    """Tests for merge_empty_segments utility."""

    def test_no_empty_segments(self):
        segments = ["hello world", "foo bar", "baz"]
        result = merge_empty_segments(segments)
        assert result == ["hello world", "foo bar", "baz"]

    def test_empty_segment_merged_into_previous(self):
        segments = ["hello", "", "world"]
        result = merge_empty_segments(segments)
        assert result == ["hello", "world"]

    def test_whitespace_only_merged(self):
        segments = ["hello", "   ", "world"]
        result = merge_empty_segments(segments)
        assert result == ["hello   ", "world"]

    def test_leading_empty_segment(self):
        segments = ["", "hello", "world"]
        result = merge_empty_segments(segments)
        assert result == ["", "hello", "world"]

    def test_empty_list(self):
        assert merge_empty_segments([]) == []

    def test_all_empty(self):
        segments = ["", "", ""]
        result = merge_empty_segments(segments)
        assert result == [""]
