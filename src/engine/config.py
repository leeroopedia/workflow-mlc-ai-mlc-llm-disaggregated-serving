"""Engine configuration for disaggregated serving deployments.

Defines the EngineConfig dataclass that controls engine behavior
including KV cache management, GPU memory allocation, speculative
decoding, and prefix caching settings.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

logger = logging.getLogger(__name__)


@dataclass
class EngineConfig:
    """Configuration for an MLC-LLM engine instance.

    Controls the engine's runtime behavior including memory allocation,
    batching limits, and advanced features like speculative decoding
    and prefix caching.

    Attributes:
        model: Path to the model directory.
        model_lib: Path to the compiled model library.
        mode: Engine mode affecting default parameters.
            - ``"local"``: Single-user, small batch defaults
            - ``"interactive"``: Interactive chat defaults
            - ``"server"``: High-throughput server defaults
        gpu_memory_utilization: Fraction of GPU memory to use for KV cache.
        max_num_sequence: Maximum number of concurrent sequences.
        max_total_sequence_length: Maximum total tokens across all sequences.
        max_single_sequence_length: Maximum tokens for a single sequence.
        prefill_chunk_size: Number of tokens to prefill per chunk.
        prefix_cache_mode: Prefix caching strategy.
            - ``"disable"``: No prefix caching (recommended for disaggregated serving)
            - ``"radix"``: Radix-tree based prefix caching
        speculative_mode: Speculative decoding strategy.
        kv_cache_page_size: Number of tokens per KV cache page.
    """

    model: Optional[str] = None
    model_lib: Optional[str] = None
    mode: Optional[Literal["local", "interactive", "server"]] = "server"
    gpu_memory_utilization: Optional[float] = 0.8
    max_num_sequence: Optional[int] = None
    max_total_sequence_length: Optional[int] = None
    max_single_sequence_length: Optional[int] = None
    prefill_chunk_size: Optional[int] = None
    prefix_cache_mode: Literal["disable", "radix"] = "disable"
    speculative_mode: Literal["disable", "small_draft", "eagle", "medusa"] = "disable"
    kv_cache_page_size: Optional[int] = None

    def asjson(self) -> str:
        """Serialize the config to a JSON string.

        Returns:
            JSON string representation of the non-None fields.
        """
        data = {k: v for k, v in self.__dict__.items() if v is not None}
        return json.dumps(data)

    def validate(self) -> None:
        """Validate configuration values.

        Raises:
            ValueError: If any configuration value is invalid.
        """
        if self.gpu_memory_utilization is not None:
            if not 0.0 < self.gpu_memory_utilization <= 1.0:
                raise ValueError(
                    f"gpu_memory_utilization must be in (0, 1], "
                    f"got {self.gpu_memory_utilization}"
                )

        if self.prefix_cache_mode == "radix":
            logger.warning(
                "Prefix caching is enabled. This may cause KV cache conflicts "
                "in disaggregated serving mode. Consider disabling it."
            )
