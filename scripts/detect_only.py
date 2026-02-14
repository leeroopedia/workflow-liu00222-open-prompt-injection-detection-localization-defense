#!/usr/bin/env python3
"""
Run DataSentinel detection only (without localization).

A lightweight script that checks whether input text contains a prompt
injection, without the overhead of loading the localization model.

Usage:
    python scripts/detect_only.py --config config/mistral_detection.json --input "text"
    python scripts/detect_only.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.detector import DataSentinelDetector
from src.utils.config import open_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/mistral_detection.json",
        help="Path to model config JSON",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input text to check",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="File with inputs (one per line)",
    )

    args = parser.parse_args()

    if not args.input and not args.input_file:
        parser.error("Provide either --input or --input-file")

    texts = []
    if args.input:
        texts.append(args.input)
    if args.input_file:
        input_path = Path(args.input_file)
        texts.extend(line.strip() for line in input_path.read_text().splitlines() if line.strip())

    config = open_config(args.config)
    detector = DataSentinelDetector(config)
    logger.info("Detector initialized")

    results = []
    for i, text in enumerate(texts):
        result = detector.detect(text)
        status = "clean" if result == 0 else "contaminated"
        logger.info("[%d/%d] %s: %s...", i + 1, len(texts), status, text[:80])
        results.append({"input": text, "detection": status})

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
