"""Microserving protocol models for disaggregated serving.

Defines the Pydantic request/response models used in the three-phase
prefill-decode handoff:
  1. PrepRecv  - Decode engine reserves KV cache slots
  2. RemoteSend - Prefill engine computes and transfers KV data
  3. StartGenerate - Decode engine begins autoregressive generation

These models extend the standard OpenAI CompletionRequest with additional
fields required for cross-engine KV cache orchestration.
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    """Minimal OpenAI-compatible completion request.

    This is a simplified version of the full OpenAI CompletionRequest
    containing only the fields relevant to disaggregated serving.
    In a production deployment, this would be imported from
    ``mlc_llm.protocol.openai_api_protocol``.
    """

    model: Optional[str] = None
    prompt: Union[str, List[int]] = ""
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = 256
    stream: bool = True
    n: int = 1
    stop: Optional[Union[str, List[str]]] = None
    user: Optional[str] = None
    debug_config: Optional[Dict[str, Any]] = None
    stream_options: Optional[Dict[str, Any]] = None


class CompletionResponse(BaseModel):
    """Minimal OpenAI-compatible completion response."""

    id: str = ""
    object: str = "text_completion"
    created: int = 0
    model: Optional[str] = None
    choices: List[Dict[str, Any]] = Field(default_factory=list)
    usage: Optional[Dict[str, Any]] = None


class PrepRecvRequest(CompletionRequest):
    """Request body for the prep_recv microserving endpoint.

    Extends CompletionRequest with a KV window end position. The decode
    engine uses this to allocate KV cache entries for receiving prefilled
    data from the prefill engine.

    Attributes:
        end: End position of the KV window. ``[0, end]`` denotes the KV
            range that will be prefilled on the prefill instance. Supports
            negative indexing (e.g., -1 means ``len(prompt) - 1``).
    """

    end: int


class PrepRecvResponse(BaseModel):
    """Response body from the prep_recv microserving endpoint.

    Attributes:
        kv_append_metadata: Base64-encoded metadata describing the allocated
            KV cache entries on the decode engine. This must be forwarded to
            the prefill engine in the subsequent remote_send call.
        prefix_matched_length: Length of the common prefix already cached on
            the decode engine (from prefix caching). The prefill engine only
            needs to compute KV data for ``prompt[prefix_matched_length:end]``.
    """

    kv_append_metadata: str
    prefix_matched_length: int


class RemoteSendRequest(CompletionRequest):
    """Request body for the remote_send microserving endpoint.

    Extends CompletionRequest with KV window boundaries and destination
    metadata. The prefill engine computes the KV cache for the specified
    token range and transfers it to the decode engine.

    Attributes:
        begin: Start position of the KV window to prefill.
        end: End position of the KV window to prefill.
        kv_addr_info: Base64-encoded KV metadata from the decode engine's
            prep_recv response.
        recv_rank: Device ID offset of the destination decode engine in the
            NVSHMEM world.
    """

    begin: int
    end: int
    kv_addr_info: str
    recv_rank: int


class StartGenerateRequest(CompletionRequest):
    """Request body for the start_generate microserving endpoint.

    Extends CompletionRequest with a KV window start position. The decode
    engine prefills any remaining tokens locally (from ``begin`` to end of
    prompt) and then starts autoregressive token generation.

    Attributes:
        begin: Start position of the local KV window on the decode engine.
            Tokens from ``[begin:]`` will be prefilled locally before
            generation begins.
    """

    begin: int
