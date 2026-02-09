#!/usr/bin/env python3
"""Launch a disaggregated serving deployment with MLC-LLM.

This is the main entry point for starting a multi-engine disaggregated
serving deployment. It sets up the router frontend and engine endpoints,
then begins accepting client requests.

Usage:
    # Basic 2-engine disaggregated deployment (1 GPU each):
    python scripts/launch_serving.py \\
        --model HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC \\
        --endpoint-hosts 127.0.0.1,127.0.0.1 \\
        --endpoint-ports 8080 8081 \\
        --endpoint-num-gpus 1 1

    # 2-engine deployment with tensor parallelism (2 GPUs each):
    python scripts/launch_serving.py \\
        --model /path/to/model \\
        --model-lib /path/to/model_lib.so \\
        --endpoint-hosts 127.0.0.1,127.0.0.1 \\
        --endpoint-ports 8080 8081 \\
        --endpoint-num-gpus 2 2

    # Round-robin mode (no disaggregation):
    python scripts/launch_serving.py \\
        --model HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC \\
        --router-mode round-robin \\
        --endpoint-hosts 127.0.0.1,127.0.0.1 \\
        --endpoint-ports 8080 8081

    # Show all options:
    python scripts/launch_serving.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.server.router_server import serve
from src.router.base_router import Router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def list_of_strings(arg: str):
    """Parse a comma-separated string into a list of strings."""
    return arg.split(",")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the compiled model directory or HuggingFace model ID "
        "(e.g., HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC)",
    )
    parser.add_argument(
        "--model-lib",
        type=str,
        default=None,
        help="Path to the compiled model library (.so/.dylib). "
        "If not provided, the engine will attempt JIT compilation.",
    )
    parser.add_argument(
        "--router-mode",
        type=str,
        choices=["disagg", "round-robin"],
        default="disagg",
        help='Routing strategy: "disagg" for disaggregated prefill-decode, '
        '"round-robin" for load balancing (default: "disagg")',
    )
    parser.add_argument(
        "--router-host",
        type=str,
        default="127.0.0.1",
        help='Host for the router frontend (default: "127.0.0.1")',
    )
    parser.add_argument(
        "--router-port",
        type=int,
        default=8000,
        help="Port for the router frontend (default: 8000)",
    )
    parser.add_argument(
        "--endpoint-hosts",
        type=list_of_strings,
        default="127.0.0.1,127.0.0.1",
        help="Comma-separated host addresses for engine endpoints "
        '(default: "127.0.0.1,127.0.0.1")',
    )
    parser.add_argument(
        "--endpoint-ports",
        nargs="*",
        type=int,
        default=[8080, 8081],
        help="Space-separated ports for engine endpoints (default: 8080 8081)",
    )
    parser.add_argument(
        "--endpoint-num-gpus",
        nargs="*",
        type=int,
        default=[1, 1],
        help="Space-separated GPU counts per engine endpoint (default: 1 1)",
    )
    parser.add_argument(
        "--enable-prefix-cache",
        action="store_true",
        default=False,
        help="Enable radix prefix caching (not recommended for disagg mode)",
    )
    parser.add_argument(
        "--pd-balance-factor",
        type=float,
        default=0.0,
        help="Prefill-decode balance factor. 0.0 = full disaggregation, "
        "higher values shift more prefill work to the decode engine (default: 0.0)",
    )

    args = parser.parse_args()

    # Validate endpoint configuration
    n_hosts = len(args.endpoint_hosts)
    n_ports = len(args.endpoint_ports)
    n_gpus = len(args.endpoint_num_gpus)
    if not (n_hosts == n_ports == n_gpus):
        parser.error(
            f"endpoint-hosts ({n_hosts}), endpoint-ports ({n_ports}), and "
            f"endpoint-num-gpus ({n_gpus}) must have the same number of entries"
        )

    if args.router_mode == "disagg" and n_hosts < 2:
        parser.error(
            "Disaggregated mode requires at least 2 engine endpoints "
            "(one prefill, one decode)"
        )

    logger.info("Starting MLC-LLM Disaggregated Serving")
    logger.info("  Model: %s", args.model)
    logger.info("  Router: %s:%d (%s mode)", args.router_host, args.router_port, args.router_mode)
    logger.info("  Endpoints: %d engines", n_hosts)
    for i in range(n_hosts):
        role = "prefill" if i == 0 and args.router_mode == "disagg" else "decode"
        logger.info(
            "    Engine %d (%s): %s:%d (%d GPU%s)",
            i,
            role,
            args.endpoint_hosts[i],
            args.endpoint_ports[i],
            args.endpoint_num_gpus[i],
            "s" if args.endpoint_num_gpus[i] > 1 else "",
        )

    serve(
        model=args.model,
        model_lib=args.model_lib,
        router_host=args.router_host,
        router_port=args.router_port,
        endpoint_hosts=args.endpoint_hosts,
        endpoint_ports=args.endpoint_ports,
        endpoint_num_gpus=args.endpoint_num_gpus,
        enable_prefix_cache=args.enable_prefix_cache,
        router_mode=args.router_mode,
        pd_balance_factor=args.pd_balance_factor,
        router_type=Router,
    )


if __name__ == "__main__":
    main()
