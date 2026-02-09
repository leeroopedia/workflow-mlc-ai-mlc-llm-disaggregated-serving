"""Debug protocol models for disaggregated serving.

Defines the DisaggConfig and DebugConfig models that carry internal
disaggregation metadata between the router and engine endpoints.
"""

from typing import Literal, Optional

from pydantic import BaseModel


class DisaggConfig(BaseModel):
    """Metadata for microserving API operations.

    Carries the disaggregation-specific configuration that the engine
    uses to determine the type of operation and the KV cache window
    parameters for each phase of the disaggregated handoff.

    Attributes:
        kind: The type of disaggregation operation. One of:
            - ``"prepare_receive"``: Allocate KV entries on decode engine
            - ``"remote_send"``: Compute and send KV from prefill engine
            - ``"start_generation"``: Begin decoding on decode engine
        kv_append_metadata: Base64-encoded KV metadata (used in remote_send).
        kv_window_begin: Start of the KV interval. Always 0 for prepare_receive.
        kv_window_end: End of the KV interval. Supports negative indexing.
        dst_group_offset: NVSHMEM group offset of the destination decode engine.
    """

    kind: Optional[Literal["prepare_receive", "remote_send", "start_generation"]] = None
    kv_append_metadata: Optional[str] = None
    kv_window_begin: Optional[int] = None
    kv_window_end: Optional[int] = None
    dst_group_offset: Optional[int] = None


class DebugConfig(BaseModel):
    """Debug and disaggregation configuration attached to requests.

    Attributes:
        ignore_eos: If True, ignore end-of-sequence tokens during generation.
        disagg_config: Optional disaggregation metadata for microserving.
    """

    ignore_eos: bool = False
    disagg_config: Optional[DisaggConfig] = None
