"""FastAPI server that fronts the disaggregated serving router.

This module sets up a FastAPI application with a ``/v1/completions``
endpoint that delegates to the Router for disaggregated request handling.
It supports both streaming and non-streaming responses, and includes
CORS middleware for cross-origin access.

In production, this corresponds to ``mlc_llm.interface.router.serve()``.
"""

import logging
import uuid
from http import HTTPStatus
from typing import AsyncGenerator, List, Literal, Optional, Type

import fastapi
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

from src.protocol.microserving import CompletionRequest, CompletionResponse
from src.router.base_router import Router

logger = logging.getLogger(__name__)


def serve(
    model: str,
    model_lib: Optional[str],
    router_host: str,
    router_port: int,
    endpoint_hosts: List[str],
    endpoint_ports: List[int],
    endpoint_num_gpus: List[int],
    enable_prefix_cache: bool,
    router_mode: Literal["disagg", "round-robin"] = "round-robin",
    pd_balance_factor: float = 0.0,
    router_type: Type[Router] = Router,
) -> None:
    """Start the disaggregated serving deployment.

    Creates the router, sets up the FastAPI application with the
    ``/v1/completions`` endpoint, and starts the uvicorn server.

    Args:
        model: Path to the compiled model directory or HuggingFace model ID.
        model_lib: Path to the compiled model library (.so/.dylib).
        router_host: Host address for the router frontend.
        router_port: Port for the router frontend.
        endpoint_hosts: List of hostnames for engine endpoints.
        endpoint_ports: List of ports for engine endpoints.
        endpoint_num_gpus: List of GPU counts per engine endpoint.
        enable_prefix_cache: Whether to enable radix prefix caching.
        router_mode: Routing strategy (``"disagg"`` or ``"round-robin"``).
        pd_balance_factor: Prefill-decode balance factor.
        router_type: Router class to instantiate (for custom routers).
    """
    # 1. Instantiate the router
    logger.info("Initializing router (type=%s, mode=%s)", router_type.__name__, router_mode)
    router = router_type(
        model=model,
        model_lib=model_lib,
        hosts=endpoint_hosts,
        ports=endpoint_ports,
        num_gpus=endpoint_num_gpus,
        enable_prefix_cache=enable_prefix_cache,
        router_mode=router_mode,
        pd_balance_factor=pd_balance_factor,
    )

    # 2. Set up FastAPI app
    router_app = fastapi.APIRouter()

    @router_app.post("/v1/completions")
    async def request_completion(
        request: CompletionRequest,
        raw_request: fastapi.Request,
    ):
        """OpenAI-compatible completion endpoint.

        Delegates to the router's handle_completion method for disaggregated
        request processing with preemption handling.
        """
        request_id = f"cmpl-{uuid.uuid4().hex[:24]}"

        if request.stream:
            stream_generator = router.handle_completion(request, request_id)
            first_response = await anext(stream_generator)

            async def completion_stream_generator() -> AsyncGenerator[str, None]:
                if isinstance(first_response, StopAsyncIteration):
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {first_response.model_dump_json(by_alias=True)}\n\n"
                async for response in stream_generator:
                    yield f"data: {response.model_dump_json(by_alias=True)}\n\n"
                yield "data: [DONE]\n\n"

            return fastapi.responses.StreamingResponse(
                completion_stream_generator(), media_type="text/event-stream"
            )

        # Non-streaming response
        output_texts: List[str] = [""] * request.n
        finish_reasons: List[Optional[str]] = [None] * request.n

        async for response in router.handle_completion(request, request_id):
            if await raw_request.is_disconnected():
                return fastapi.responses.JSONResponse(
                    status_code=HTTPStatus.BAD_REQUEST,
                    content={"error": "Request disconnected"},
                )
            for choice in response.choices:
                idx = choice.get("index", 0)
                text = choice.get("text", "")
                output_texts[idx] += text
                reason = choice.get("finish_reason")
                if reason is not None and finish_reasons[idx] is None:
                    finish_reasons[idx] = reason

        return CompletionResponse(
            id=request_id,
            model=request.model,
            choices=[
                {
                    "index": i,
                    "text": output_texts[i],
                    "finish_reason": finish_reasons[i],
                }
                for i in range(request.n)
            ],
        )

    @router_app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "ok"}

    app = fastapi.FastAPI(title="MLC-LLM Disaggregated Serving Router")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router_app)

    # 3. Run
    logger.info("Starting router server on %s:%d", router_host, router_port)
    uvicorn.run(app, host=router_host, port=router_port, log_level="info")
