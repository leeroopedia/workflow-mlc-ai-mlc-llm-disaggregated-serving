"""Microserving API endpoints for engine instances.

These endpoints are registered on each engine instance and are called by
the router during the three-phase disaggregated handoff:

  - ``/microserving/prep_recv`` - Allocate KV cache entries on the decode engine
  - ``/microserving/remote_send`` - Trigger prefill and KV transfer on the prefill engine
  - ``/microserving/start_generate`` - Begin autoregressive generation on the decode engine

In a full MLC-LLM deployment, these endpoints delegate to the native C++
engine actions (``disagg_prepare_recv.cc``, ``disagg_remote_send.cc``).
This reference implementation shows the endpoint structure and protocol.
"""

import logging

import fastapi

from src.protocol.debug import DisaggConfig
from src.protocol.microserving import (
    PrepRecvRequest,
    PrepRecvResponse,
    RemoteSendRequest,
    StartGenerateRequest,
)

logger = logging.getLogger(__name__)

app = fastapi.APIRouter()


@app.post("/microserving/prep_recv")
async def prep_recv(
    request: PrepRecvRequest,
    raw_request: fastapi.Request,
) -> PrepRecvResponse:
    """Prepare the decode engine to receive KV cache data.

    Allocates KV cache entries for the specified prompt range, matches
    any cached prefix (when prefix caching is enabled), and returns
    metadata that the prefill engine needs to transfer KV data.

    In MLC-LLM, this sets a DisaggConfig with ``kind="prepare_receive"``
    and delegates to the engine's completion handler, which triggers the
    C++ ``DisaggPrepareReceive`` action.

    Args:
        request: PrepRecvRequest containing the prompt and KV window end.
        raw_request: Raw FastAPI request object.

    Returns:
        PrepRecvResponse with KV metadata and prefix match length.
    """
    logger.info("prep_recv: end=%d", request.end)

    # In production, this configures the disaggregation and delegates to
    # the engine. Here we show the protocol structure.
    disagg_config = DisaggConfig(
        kind="prepare_receive",
        kv_window_begin=0,
        kv_window_end=request.end,
    )
    logger.debug("DisaggConfig: %s", disagg_config.model_dump_json())

    # The engine would return actual KV metadata and prefix match info.
    # This placeholder shows the expected response structure.
    return PrepRecvResponse(
        kv_append_metadata="<base64-encoded-kv-metadata>",
        prefix_matched_length=0,
    )


@app.post("/microserving/remote_send")
async def remote_send(
    request: RemoteSendRequest,
    raw_request: fastapi.Request,
):
    """Compute and send KV cache data from prefill engine to decode engine.

    The prefill engine processes the specified token range, computes
    the KV cache, and transfers it to the decode engine via NVSHMEM
    using the address metadata from the prep_recv response.

    In MLC-LLM, this sets a DisaggConfig with ``kind="remote_send"``
    and delegates to the engine, which triggers the C++ ``DisaggRemoteSend``
    action.

    Args:
        request: RemoteSendRequest with token range and destination metadata.
        raw_request: Raw FastAPI request object.

    Returns:
        Empty dict on success.
    """
    logger.info(
        "remote_send: begin=%d, end=%d, recv_rank=%d",
        request.begin,
        request.end,
        request.recv_rank,
    )

    disagg_config = DisaggConfig(
        kind="remote_send",
        kv_window_begin=request.begin,
        kv_window_end=request.end,
        kv_append_metadata=request.kv_addr_info,
        dst_group_offset=request.recv_rank,
    )
    logger.debug("DisaggConfig: %s", disagg_config.model_dump_json())

    return {}


@app.post("/microserving/start_generate")
async def start_generate(
    request: StartGenerateRequest,
    raw_request: fastapi.Request,
):
    """Begin autoregressive generation on the decode engine.

    The decode engine prefills any remaining tokens (from ``begin`` to
    end of prompt) locally and starts generating tokens. Returns the
    same response format as ``/v1/completions``.

    In MLC-LLM, this sets a DisaggConfig with ``kind="start_generation"``
    and delegates to the standard completion handler for generation.

    Args:
        request: StartGenerateRequest with local prefill begin position.
        raw_request: Raw FastAPI request object.

    Returns:
        Streaming or non-streaming completion response.
    """
    logger.info("start_generate: begin=%d", request.begin)

    disagg_config = DisaggConfig(
        kind="start_generation",
        kv_window_begin=request.begin,
    )
    logger.debug("DisaggConfig: %s", disagg_config.model_dump_json())

    # In production, this delegates to request_completion() for actual generation.
    # Placeholder response for reference.
    return {
        "id": "cmpl-placeholder",
        "object": "text_completion",
        "choices": [
            {
                "index": 0,
                "text": "",
                "finish_reason": "stop",
            }
        ],
    }
