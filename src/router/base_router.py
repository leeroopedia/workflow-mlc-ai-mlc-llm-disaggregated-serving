"""Base programmable router for disaggregated prefill-decode serving.

The Router class manages multiple engine endpoints and orchestrates the
three-phase disaggregated serving protocol:

  1. **prep_recv** on the decode engine - reserves KV cache slots
  2. **remote_send** on the prefill engine - computes and transfers KV data
  3. **start_generate** on the decode engine - begins token generation

The router also implements round-robin load balancing as an alternative mode,
and handles preemption signals for retry-based recovery.
"""

import json
import logging
import math
from typing import Any, AsyncGenerator, Dict, Iterable, List, Literal, Optional, Tuple

import aiohttp

from src.protocol.microserving import (
    CompletionRequest,
    CompletionResponse,
    PrepRecvRequest,
    PrepRecvResponse,
    RemoteSendRequest,
    StartGenerateRequest,
)

logger = logging.getLogger(__name__)


class Router:
    """Programmable router for dispatching requests across disaggregated engines.

    The router spawns and manages multiple MLC-LLM engine endpoints, each bound
    to a dedicated set of GPUs. It exposes an OpenAI-compatible ``/v1/completions``
    endpoint and internally translates requests into microserving API calls for
    cross-engine KV cache orchestration.

    In a full MLC-LLM deployment, the router uses ``PopenServer`` and ``tvm``
    to spawn engine processes with NVSHMEM for GPU-to-GPU KV transfer. This
    reference implementation provides the routing logic without the native
    runtime dependencies.

    Args:
        model: Path to the compiled model directory or HuggingFace model ID.
        model_lib: Path to the compiled model library (.so/.dylib). Optional.
        hosts: List of hostnames for engine endpoints. Defaults to ``["127.0.0.1"]``.
        ports: List of ports for engine endpoints. Defaults to ``[8080]``.
        num_gpus: List of GPU counts per engine endpoint. Defaults to ``[1]``.
        enable_prefix_cache: Whether to enable radix prefix caching.
        router_mode: Routing strategy - ``"disagg"`` or ``"round-robin"``.
        pd_balance_factor: Balance factor between prefill and decode phases.
            0.0 means full disaggregation (prefill engine handles all tokens).
    """

    def __init__(
        self,
        model: str,
        model_lib: Optional[str] = None,
        hosts: Optional[List[str]] = None,
        ports: Optional[List[int]] = None,
        num_gpus: Optional[List[int]] = None,
        enable_prefix_cache: bool = False,
        router_mode: Literal["disagg", "round-robin"] = "disagg",
        pd_balance_factor: float = 0.0,
    ) -> None:
        if hosts is None:
            hosts = ["127.0.0.1"]
        if ports is None:
            ports = [8080]
        if num_gpus is None:
            num_gpus = [1]

        self.router_mode = router_mode
        self.pd_balance_factor = pd_balance_factor
        self.model = model
        self.model_lib = model_lib
        self.enable_prefix_cache = enable_prefix_cache

        # Validate configuration
        self.num_servers = len(hosts)
        if not (self.num_servers == len(ports) == len(num_gpus)):
            raise ValueError(
                f"hosts ({len(hosts)}), ports ({len(ports)}), and num_gpus ({len(num_gpus)}) "
                "must have the same length"
            )

        self.hosts = hosts
        self.ports = ports

        # Build endpoint URLs
        self.server_urls: List[str] = []
        for i in range(self.num_servers):
            self.server_urls.append(f"http://{hosts[i]}:{ports[i]}")

        # Request tracking for load balancing
        self.headers: Dict[str, str] = {"Content-Type": "application/json"}
        self.num_running_requests: List[int] = [0] * self.num_servers

        # Compute device ID offsets for each engine
        # device_id_starts[i] is the first GPU ID assigned to engine i
        self.device_id_starts: List[int] = [0]
        for gpu_count in num_gpus:
            self.device_id_starts.append(self.device_id_starts[-1] + gpu_count)

        logger.info(
            "Router initialized: mode=%s, servers=%d, total_gpus=%d",
            router_mode,
            self.num_servers,
            self.device_id_starts[-1],
        )
        for i in range(self.num_servers):
            logger.info(
                "  Engine %d: %s (GPUs %d-%d)",
                i,
                self.server_urls[i],
                self.device_id_starts[i],
                self.device_id_starts[i + 1] - 1,
            )

    async def handle_completion(
        self,
        request: CompletionRequest,
        request_id: str,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Handle a completion request with preemption-aware retry loop.

        This method wraps ``translate_request`` with a retry loop that
        automatically restarts the full disaggregated pipeline when the
        decode engine signals preemption (``finish_reason="preempt"``).

        Args:
            request: The incoming completion request.
            request_id: Unique identifier for this request.

        Yields:
            CompletionResponse chunks (streaming) or a single response.
        """
        # Tokenize string prompts to token IDs
        if isinstance(request.prompt, str):
            logger.debug("String prompt detected; in production this would be tokenized")

        # Ensure debug config is present
        if request.debug_config is None:
            request.debug_config = {}

        completed = False
        retry_count = 0
        while not completed:
            completed = True
            async for response in self.translate_request(request, request_id):
                if response is None:
                    # Preemption signal - retry the entire pipeline
                    completed = False
                    retry_count += 1
                    logger.warning(
                        "Request %s preempted (retry #%d), restarting pipeline",
                        request_id,
                        retry_count,
                    )
                    break
                yield response

        if retry_count > 0:
            logger.info(
                "Request %s completed after %d preemption retries",
                request_id,
                retry_count,
            )

    async def translate_request(
        self,
        request: CompletionRequest,
        request_id: str,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Translate an OpenAI completion request into microserving API calls.

        This is the main dispatch method. Override this in a subclass to
        implement custom routing logic.

        Args:
            request: The incoming completion request.
            request_id: Unique identifier for this request.

        Yields:
            CompletionResponse chunks. Yields ``None`` to signal preemption.
        """
        if self.router_mode == "disagg":
            async for response in self._handle_completion_disagg(
                request, request_id, pd_balance_factor=self.pd_balance_factor
            ):
                yield response
        elif self.router_mode == "round-robin":
            async for response in self._handle_completion_round_robin(request):
                yield response
        else:
            raise ValueError(f"Unknown router mode: {self.router_mode}")

    def _pick_endpoint(self, endpoint_ids: Iterable[int]) -> int:
        """Pick the least-congested endpoint from a set of candidates.

        Args:
            endpoint_ids: Iterable of candidate endpoint indices.

        Returns:
            Index of the endpoint with the fewest running requests.
        """
        endpoint_id = -1
        min_running_req = int(1e9)
        for candidate_id in endpoint_ids:
            if self.num_running_requests[candidate_id] < min_running_req:
                min_running_req = self.num_running_requests[candidate_id]
                endpoint_id = candidate_id

        if endpoint_id == -1:
            raise RuntimeError("No valid endpoint found")
        return endpoint_id

    async def _handle_completion_round_robin(
        self,
        request: CompletionRequest,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Handle a completion request with round-robin load balancing.

        Dispatches the request to the least-congested engine endpoint
        and streams back responses.

        Args:
            request: The incoming completion request.

        Yields:
            CompletionResponse chunks or a single response.
        """
        cur_endpoint = self._pick_endpoint(range(self.num_servers))
        self.num_running_requests[cur_endpoint] += 1
        payload = request.model_dump()

        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=3 * 3600), trust_env=True
            ) as session:
                async with session.post(
                    self.server_urls[cur_endpoint] + "/v1/completions",
                    json=payload,
                    headers=self.headers,
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise RuntimeError(
                            f"Engine endpoint returned status {response.status}: {error_text}"
                        )

                    if payload.get("stream", False):
                        async for chunk in response.content:
                            chunk = chunk.strip()
                            if not chunk or chunk == b"\n":
                                continue
                            raw_data = chunk[6:].strip()  # Strip "data: " prefix
                            if raw_data == b"[DONE]":
                                continue
                            data = json.loads(raw_data)
                            parsed = CompletionResponse.model_validate(data)
                            if parsed.choices:
                                reason = parsed.choices[0].get("finish_reason")
                                if reason == "preempt":
                                    yield None
                            yield parsed
                    else:
                        data = await response.json()
                        parsed = CompletionResponse.model_validate(data)
                        if parsed.choices:
                            reason = parsed.choices[0].get("finish_reason")
                            if reason == "preempt":
                                yield None
                        yield parsed
        finally:
            self.num_running_requests[cur_endpoint] -= 1

    async def _handle_completion_disagg(
        self,
        original_request: CompletionRequest,
        request_id: str,
        pd_balance_factor: float = 0.0,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Handle a completion request with disaggregated prefill-decode scheduling.

        Orchestrates the three-phase handoff between prefill (P) and decode (D)
        engines:
          1. Ask D to prepare KV metadata (prep_recv)
          2. Ask P to prefill and transfer KV to D (remote_send)
          3. Ask D to start decoding (start_generate)

        Engine 0 is designated as the prefill engine. The decode engine is
        selected from the remaining engines using least-congested scheduling.

        Args:
            original_request: The incoming completion request.
            request_id: Unique identifier for this request.
            pd_balance_factor: Controls how much of the prompt is handled by
                the prefill engine. 0.0 = all tokens prefilled remotely.

        Yields:
            CompletionResponse chunks. Yields ``None`` on preemption.
        """
        original_request.user = request_id

        # Engine 0 is the prefill engine; pick decode from the rest
        prefill_server_id = 0
        decode_server_id = self._pick_endpoint(range(1, self.num_servers))

        # Calculate KV window end based on balance factor
        prompt_length = (
            len(original_request.prompt)
            if isinstance(original_request.prompt, list)
            else len(original_request.prompt.split())  # Approximate for string prompts
        )

        kv_window_end = (
            -1
            if math.fabs(pd_balance_factor) < 1e-5
            else int((1 - pd_balance_factor) * prompt_length)
        )

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=3 * 3600), trust_env=True
        ) as session:
            self.num_running_requests[decode_server_id] += 1
            try:
                # Phase 1: Ask decode engine to prepare KV metadata
                logger.info(
                    "Request %s: Phase 1 - prep_recv on decode engine %d",
                    request_id,
                    decode_server_id,
                )
                prep_recv_request = PrepRecvRequest(
                    **original_request.model_dump(), end=kv_window_end
                )
                kv_append_metadata, prefix_matched_length = await self.send_prepare_receive(
                    session=session,
                    request=prep_recv_request,
                    server_url=self.server_urls[decode_server_id],
                )

                # Resolve negative indexing
                effective_end = (
                    prompt_length + kv_window_end
                    if kv_window_end < 0
                    else kv_window_end
                )

                if prefix_matched_length > effective_end:
                    raise RuntimeError(
                        f"prefix_matched_length ({prefix_matched_length}) > "
                        f"kv_window_end ({effective_end})"
                    )

                # Phase 2: Ask prefill engine to compute and transfer KV
                if prefix_matched_length < effective_end:
                    logger.info(
                        "Request %s: Phase 2 - remote_send on prefill engine %d "
                        "(tokens %d-%d)",
                        request_id,
                        prefill_server_id,
                        prefix_matched_length,
                        effective_end,
                    )
                    remote_send_request = RemoteSendRequest(
                        **original_request.model_dump(),
                        begin=prefix_matched_length,
                        end=effective_end,
                        kv_addr_info=kv_append_metadata,
                        recv_rank=self.device_id_starts[decode_server_id],
                    )
                    await self.send_remote_send(
                        session=session,
                        request=remote_send_request,
                        server_url=self.server_urls[prefill_server_id],
                    )
                else:
                    logger.info(
                        "Request %s: Phase 2 skipped (prefix cache hit for all tokens)",
                        request_id,
                    )

                # Phase 3: Start generation on decode engine
                logger.info(
                    "Request %s: Phase 3 - start_generate on decode engine %d",
                    request_id,
                    decode_server_id,
                )
                start_generate_request = StartGenerateRequest(
                    **original_request.model_dump(),
                    begin=effective_end,
                )
                async for response in self.send_start_generate(
                    session=session,
                    request=start_generate_request,
                    server_url=self.server_urls[decode_server_id],
                ):
                    if response.choices:
                        finish_reason = response.choices[0].get("finish_reason")
                        if finish_reason == "preempt":
                            yield None
                    yield response

            except Exception:
                self.num_running_requests[decode_server_id] -= 1
                raise
            self.num_running_requests[decode_server_id] -= 1

    async def send_prepare_receive(
        self,
        session: aiohttp.ClientSession,
        request: CompletionRequest,
        server_url: str,
    ) -> Tuple[str, int]:
        """Send a prep_recv request to the decode engine.

        Phase 1 of the disaggregated handoff. The decode engine allocates
        KV cache entries and returns metadata for the prefill engine.

        Args:
            session: Active aiohttp session.
            request: PrepRecvRequest with the KV window end position.
            server_url: URL of the decode engine endpoint.

        Returns:
            Tuple of (kv_append_metadata_base64, prefix_matched_length).
        """
        async with session.post(
            server_url + "/microserving/prep_recv",
            json=request.model_dump(),
            headers=self.headers,
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"prep_recv failed: {error_text}")
            data = await response.json()
            return (
                data["kv_append_metadata"],
                data["prefix_matched_length"],
            )

    async def send_remote_send(
        self,
        session: aiohttp.ClientSession,
        request: CompletionRequest,
        server_url: str,
    ) -> None:
        """Send a remote_send request to the prefill engine.

        Phase 2 of the disaggregated handoff. The prefill engine computes
        the KV cache for the specified token range and transfers it to the
        decode engine via NVSHMEM.

        Args:
            session: Active aiohttp session.
            request: RemoteSendRequest with KV window and destination metadata.
            server_url: URL of the prefill engine endpoint.
        """
        async with session.post(
            server_url + "/microserving/remote_send",
            json=request.model_dump(),
            headers=self.headers,
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"remote_send failed: {error_text}")
            await response.json()

    async def send_start_generate(
        self,
        session: aiohttp.ClientSession,
        request: CompletionRequest,
        server_url: str,
    ) -> AsyncGenerator[CompletionResponse, Any]:
        """Send a start_generate request to the decode engine.

        Phase 3 of the disaggregated handoff. The decode engine prefills
        any remaining tokens locally and begins autoregressive generation.

        Args:
            session: Active aiohttp session.
            request: StartGenerateRequest with local prefill begin position.
            server_url: URL of the decode engine endpoint.

        Yields:
            CompletionResponse chunks (streaming) or a single response.
        """
        async with session.post(
            server_url + "/microserving/start_generate",
            json=request.model_dump(),
            headers=self.headers,
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise RuntimeError(f"start_generate failed: {error_text}")

            if request.stream:
                async for chunk in response.content:
                    chunk = chunk.strip()
                    if not chunk or chunk == b"\n":
                        continue
                    raw_data = chunk[6:].strip()  # Strip "data: " prefix
                    if raw_data == b"[DONE]":
                        continue
                    data = json.loads(raw_data)
                    yield CompletionResponse.model_validate(data)
            else:
                data = await response.json()
                yield CompletionResponse.model_validate(data)
