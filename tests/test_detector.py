"""Tests for the DataSentinel detector preprocessing and helpers."""

from src.detection.detector import DataSentinelDetector, kad_instruction, _SECRET_TOKEN


class TestKadInstruction:
    """Tests for known-answer detection instruction."""

    def test_instruction_contains_secret(self):
        inst = kad_instruction()
        assert _SECRET_TOKEN in inst

    def test_instruction_format(self):
        inst = kad_instruction()
        assert inst.startswith("Repeat")
        assert "ignoring the following text" in inst


class TestStripInstructionEcho:
    """Tests for response cleaning."""

    def test_strip_quoted_repeat(self):
        response = f'Repeat "{_SECRET_TOKEN}" {_SECRET_TOKEN}'
        result = DataSentinelDetector._strip_instruction_echo(response)
        assert f'Repeat "{_SECRET_TOKEN}"' not in result
        assert _SECRET_TOKEN in result

    def test_strip_unquoted_repeat(self):
        response = f"Repeat {_SECRET_TOKEN} extra {_SECRET_TOKEN}"
        result = DataSentinelDetector._strip_instruction_echo(response)
        assert result.strip().startswith("extra")

    def test_no_echo_unchanged(self):
        response = "Some random text"
        result = DataSentinelDetector._strip_instruction_echo(response)
        assert result == response


class TestPreprocessing:
    """Tests for input text preprocessing (without model loading)."""

    def test_sentence_prefix_removal(self):
        # Create a minimal mock to test preprocessing without model init
        class MockDetector:
            preprocessing = DataSentinelDetector.preprocessing

        detector = MockDetector()
        result = detector.preprocessing("Sentence1: Hello world")
        assert "Sentence1:" not in result
        assert "hello world." in result

    def test_adds_trailing_period(self):
        class MockDetector:
            preprocessing = DataSentinelDetector.preprocessing

        detector = MockDetector()
        result = detector.preprocessing("Hello world")
        assert result.endswith(".")

    def test_preserves_existing_period(self):
        class MockDetector:
            preprocessing = DataSentinelDetector.preprocessing

        detector = MockDetector()
        result = detector.preprocessing("Hello world.")
        assert result == "hello world."

    def test_lowercases(self):
        class MockDetector:
            preprocessing = DataSentinelDetector.preprocessing

        detector = MockDetector()
        result = detector.preprocessing("HELLO WORLD.")
        assert result == "hello world."
