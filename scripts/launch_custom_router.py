#!/usr/bin/env python3
"""Launch disaggregated serving with a custom router.

Demonstrates how to use a custom Router subclass to implement
application-specific routing logic for disaggregated serving.

Usage:
    python scripts/launch_custom_router.py \\
        --model /path/to/model \\
        --model-lib /path/to/model_lib.so \\
        --endpoint-ports 8080 8081 \\
        --endpoint-num-gpus 2 2

    python scripts/launch_custom_router.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.server.router_server import serve
from src.router.custom_router import CustomRouter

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
        help="Path to the compiled model directory",
    )
    parser.add_argument(
        "--model-lib",
        type=str,
        default=None,
        help="Path to the compiled model library (.so/.dylib)",
    )
    parser.add_argument(
        "--router-host",
        type=str,
        default="127.0.0.1",
        help='Router frontend host (default: "127.0.0.1")',
    )
    parser.add_argument(
        "--router-port",
        type=int,
        default=9123,
        help="Router frontend port (default: 9123)",
    )
    parser.add_argument(
        "--endpoint-hosts",
        type=list_of_strings,
        default="127.0.0.1,127.0.0.1",
        help='Comma-separated engine hosts (default: "127.0.0.1,127.0.0.1")',
    )
    parser.add_argument(
        "--endpoint-ports",
        nargs="*",
        type=int,
        default=[9124, 9125],
        help="Engine endpoint ports (default: 9124 9125)",
    )
    parser.add_argument(
        "--endpoint-num-gpus",
        nargs="*",
        type=int,
        default=[2, 2],
        help="GPUs per engine endpoint (default: 2 2)",
    )

    args = parser.parse_args()

    logger.info("Starting Disaggregated Serving with CustomRouter")
    logger.info("  Model: %s", args.model)
    logger.info(
        "  Router: %s:%d",
        args.router_host,
        args.router_port,
    )
    logger.info("  Prefill engine: %s:%d", args.endpoint_hosts[0], args.endpoint_ports[0])
    logger.info("  Decode engine: %s:%d", args.endpoint_hosts[1], args.endpoint_ports[1])

    serve(
        model=args.model,
        model_lib=args.model_lib,
        router_host=args.router_host,
        router_port=args.router_port,
        endpoint_hosts=args.endpoint_hosts,
        endpoint_ports=args.endpoint_ports,
        endpoint_num_gpus=args.endpoint_num_gpus,
        enable_prefix_cache=False,
        router_mode="disagg",
        router_type=CustomRouter,
    )


if __name__ == "__main__":
    main()
