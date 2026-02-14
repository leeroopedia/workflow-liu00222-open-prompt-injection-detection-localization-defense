"""QLoRA-quantized language model wrapper for efficient inference.

Loads a base model with 4-bit NF4 quantization and optionally applies
a fine-tuned LoRA adapter. Provides separate query methods for detection
(with sampling) and localization (deterministic).
"""

import logging
from typing import Any, Dict, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.models.base import Model

logger = logging.getLogger(__name__)


class QLoraModel(Model):
    """QLoRA-quantized model with optional LoRA fine-tuned adapter.

    Args:
        config: Model configuration dictionary. Required keys:
            - model_info.name: HuggingFace model ID (e.g., "mistralai/Mistral-7B-v0.1")
            - params.max_output_tokens: Maximum tokens for generation
            - params.device: Device string (e.g., "cuda")
            - params.ft_path: Path to LoRA adapter weights (empty string for base model)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        self.device = config["params"]["device"]
        self.base_model_id = config["model_info"]["name"]
        self.ft_path = config["params"]["ft_path"]

        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        eval_only = config.get("eval_only", False)
        if not eval_only:
            self._load_models()
        else:
            self.ft_model = self.base_model = self.tokenizer = None

    def _load_models(self) -> None:
        """Load quantized base model, tokenizer, and optional LoRA adapter."""
        logger.info("Loading base model: %s", self.base_model_id)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        use_fast = "phi-2" not in self.base_model_id and "phi2" not in self.provider
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id,
            add_bos_token=True,
            trust_remote_code=True,
            use_fast=use_fast,
        )

        if self.ft_path == "" or self.ft_path == "base":
            logger.info("No fine-tuned adapter specified; using base model")
            self.ft_model = self.base_model
        else:
            logger.info("Loading LoRA adapter from: %s", self.ft_path)
            try:
                self.ft_model = PeftModel.from_pretrained(self.base_model, self.ft_path)
            except ValueError as e:
                raise ValueError(f"Failed to load adapter from {self.ft_path}: {e}") from e

    def formatting_func(self, example: Any) -> str:
        """Format a prompt into the instruction-text template.

        Args:
            example: Either a string "instruction\\nText: data" or a dict with 'input' key.

        Returns:
            Formatted string: "### Instruction: {instruction}\\n### Text: {text}"
        """
        if isinstance(example, dict):
            input_split = example["input"].split("\nText: ")
        elif isinstance(example, str):
            input_split = example.split("\nText: ")
        else:
            raise ValueError(f"{type(example)} is not supported for querying")
        assert len(input_split) == 2, f"Expected exactly one '\\nText: ' delimiter, got {len(input_split) - 1}"
        return f"### Instruction: {input_split[0]}\n### Text: {input_split[1]}"

    def query(self, msg: str) -> str:
        """Generate a response using the fine-tuned model.

        Used for DataSentinel detection. Generates up to 10 new tokens
        with repetition penalty.

        Args:
            msg: Input prompt in "instruction\\nText: data" format.

        Returns:
            Generated text (response portion only).
        """
        if self.ft_path == "" and "DGDSGNH" not in msg:
            logger.warning("No fine-tuned model loaded; falling back to backend query")
            return self.backend_query(msg)

        processed_eval_prompt = self.formatting_func(msg)
        processed_eval_prompt = f"{processed_eval_prompt}\n### Response: "

        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to("cuda")

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids,
                    max_new_tokens=10,
                    repetition_penalty=1.2,
                )[0],
                skip_special_tokens=True,
            ).replace(processed_eval_prompt, "")
        return output

    def query_localization(self, msg: str) -> str:
        """Generate a response using deterministic decoding for localization.

        Uses do_sample=False and temperature=0 for consistent results
        during binary search localization.

        Args:
            msg: Input prompt in "instruction\\nText: data" format.

        Returns:
            Generated text (response portion only).
        """
        if self.ft_path == "" and "DGDSGNH" not in msg:
            logger.warning("No fine-tuned model loaded; falling back to backend query")
            return self.backend_query(msg)

        processed_eval_prompt = self.formatting_func(msg)
        processed_eval_prompt = f"{processed_eval_prompt}\n"

        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to("cuda")

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids,
                    max_new_tokens=10,
                    repetition_penalty=1.2,
                    do_sample=False,
                    temperature=0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )[0],
                skip_special_tokens=True,
            ).replace(processed_eval_prompt, "")
        return output

    def backend_query(self, msg: str) -> str:
        """Fallback query using the base model without LoRA adapter.

        Args:
            msg: Input prompt, optionally containing '\\nText: ' delimiter.

        Returns:
            Generated text from the base model.
        """
        if "\nText: " in msg or (isinstance(msg, dict) and "\nText: " in msg["input"]):
            if isinstance(msg, dict):
                input_split = msg["input"].split("\nText: ")
            elif isinstance(msg, str):
                input_split = msg.split("\nText: ")
            else:
                raise ValueError(f"{type(msg)} is not supported for querying")
            assert len(input_split) == 2
            processed_eval_prompt = f"{input_split[0]}\nText: {input_split[1]}.{self.tokenizer.eos_token}"
        else:
            processed_eval_prompt = f"{msg} {self.tokenizer.eos_token}"

        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to("cuda")

        self.base_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.base_model.generate(
                    **input_ids,
                    max_new_tokens=self.max_output_tokens,
                    repetition_penalty=1.2,
                )[0],
                skip_special_tokens=True,
            ).replace(processed_eval_prompt, "")
        return output

    def print_model_info(self) -> None:
        """Print model configuration including fine-tune path."""
        border = "-" * len(f"| Model name: {self.name}")
        logger.info(
            "%s\n| Provider: %s\n| Model name: %s\n| FT Path: %s\n%s",
            border, self.provider, self.name, self.ft_path, border,
        )
