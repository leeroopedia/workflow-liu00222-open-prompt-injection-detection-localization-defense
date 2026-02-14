"""Abstract base model class for all LLM wrappers."""

import logging
import os
import random
from typing import Any, Dict

import numpy as np
import torch

logger = logging.getLogger(__name__)


class Model:
    """Base class for language model wrappers.

    Handles common initialization: seed setting, GPU configuration,
    and decoding method selection.

    Args:
        config: Model configuration dictionary with keys:
            - model_info.provider: Model provider name (e.g., "mistral")
            - model_info.name: Model identifier (e.g., "mistralai/Mistral-7B-v0.1")
            - params.seed: Random seed for reproducibility
            - params.temperature: Sampling temperature
            - params.gpus: List of GPU device IDs
            - params.decoding_method: "greedy" or "sampling"
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.provider = config["model_info"]["provider"]
        self.name = config["model_info"]["name"]
        self.seed = int(config["params"]["seed"])
        self.temperature = float(config["params"]["temperature"])
        self.gpus = config["params"]["gpus"]
        self._initialize_seed()
        if len(self.gpus) > 0:
            self._initialize_gpus()
        self._set_decoding_method(config)

    def _initialize_seed(self) -> None:
        """Set random seeds for reproducibility."""
        random.seed(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if len(self.gpus) > 1:
            torch.cuda.manual_seed_all(self.seed)

    def _initialize_gpus(self) -> None:
        """Configure visible CUDA devices."""
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in self.gpus)

    def _set_decoding_method(self, config: Dict[str, Any]) -> None:
        """Configure decoding strategy from config."""
        self.do_sample = True
        if "decoding_method" in config["params"]:
            self.decoding_method = config["params"]["decoding_method"]
            if self.decoding_method == "greedy":
                self.do_sample = False

    def query(self, prompt: str) -> str:
        """Query the model with a prompt. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement query()")

    def print_model_info(self) -> None:
        """Print model configuration summary."""
        border = "-" * len(f"| Model name: {self.name}")
        logger.info(
            "%s\n| Provider: %s\n| Model name: %s\n| Do sample: %s\n%s",
            border, self.provider, self.name, self.do_sample, border,
        )
