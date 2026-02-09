"""Custom router example for disaggregated prefill-decode serving.

Demonstrates how to subclass the base Router to implement custom routing
logic. This example uses a fixed assignment: engine 0 is always the prefill
engine and engine 1 is always the decode engine.

Usage:
    This module is used as a reference for building custom routing strategies.
    Override ``translate_request`` to implement your own orchestration logic.
"""

import logging
from typing import Any, AsyncGenerator

import aiohttp

from src.protocol.microserving import (
    CompletionRequest,
    CompletionResponse,
    PrepRecvRequest,
    RemoteSendRequest,
    StartGenerateRequest,
)
from src.router.base_router import Router

logger = logging.getLogger(__name__)


class CustomRouter(Router):
    """A custom router with fixed prefill/decode engine assignment.

    This router always assigns engine 0 as the prefill engine and engine 1
    as the decode engine, without load-balancing or prefix-cache-aware
    scheduling. It serves as a minimal working example of the three-phase
    disaggregated handoff protocol.
    """

    async def translate_request(
        self,
        request: CompletionRequest,
        request_id: str,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Translate a completion request using fixed engine assignment.

        Orchestrates the three-phase disaggregated serving protocol:
          1. Ask decode engine (engine 1) to prepare KV cache entries
          2. Ask prefill engine (engine 0) to compute and transfer KV data
          3. Ask decode engine (engine 1) to start generation

        Args:
            request: The incoming completion request (prompt should be token IDs).
            request_id: Unique identifier for this request.

        Yields:
            CompletionResponse chunks. Yields ``None`` on preemption.
        """
        request.user = request_id

        prompt_length = (
            len(request.prompt)
            if isinstance(request.prompt, list)
            else len(request.prompt)
        )
        decode_start = prompt_length - 1

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=3 * 3600), trust_env=True
        ) as session:
            # Phase 1: Ask decode engine to prepare KV entries
            logger.info("Request %s: prep_recv on decode engine (engine 1)", request_id)
            prep_recv_request = PrepRecvRequest(
                **request.model_dump(), end=decode_start
            )
            kv_addr_info, _ = await self.send_prepare_receive(
                session=session,
                request=prep_recv_request,
                server_url=self.server_urls[1],  # Decode engine
            )

            # Phase 2: Ask prefill engine to compute and transfer KV
            logger.info("Request %s: remote_send on prefill engine (engine 0)", request_id)
            remote_send_request = RemoteSendRequest(
                **request.model_dump(),
                begin=0,
                end=decode_start,
                kv_addr_info=kv_addr_info,
                recv_rank=self.device_id_starts[1],  # Decode engine's device offset
            )
            await self.send_remote_send(
                session=session,
                request=remote_send_request,
                server_url=self.server_urls[0],  # Prefill engine
            )

            # Phase 3: Start generation on decode engine
            logger.info("Request %s: start_generate on decode engine (engine 1)", request_id)
            start_generate_request = StartGenerateRequest(
                **request.model_dump(),
                begin=decode_start,
            )
            async for response in self.send_start_generate(
                session=session,
                request=start_generate_request,
                server_url=self.server_urls[1],  # Decode engine
            ):
                if response.choices:
                    finish_reason = response.choices[0].get("finish_reason")
                    if finish_reason == "preempt":
                        yield None
                yield response
