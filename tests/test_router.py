"""Tests for the Router class."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.router.base_router import Router
from src.router.custom_router import CustomRouter


class TestRouterInit:
    """Tests for Router initialization."""

    def test_default_config(self):
        router = Router(model="/path/to/model")
        assert router.num_servers == 1
        assert router.server_urls == ["http://127.0.0.1:8080"]
        assert router.router_mode == "disagg"
        assert router.pd_balance_factor == 0.0

    def test_custom_config(self):
        router = Router(
            model="/path/to/model",
            hosts=["10.0.0.1", "10.0.0.2"],
            ports=[9000, 9001],
            num_gpus=[2, 4],
            router_mode="round-robin",
        )
        assert router.num_servers == 2
        assert router.server_urls == ["http://10.0.0.1:9000", "http://10.0.0.2:9001"]
        assert router.router_mode == "round-robin"

    def test_device_id_starts(self):
        router = Router(
            model="/path/to/model",
            hosts=["h1", "h2", "h3"],
            ports=[8080, 8081, 8082],
            num_gpus=[2, 4, 1],
        )
        # device_id_starts should be [0, 2, 6, 7]
        assert router.device_id_starts == [0, 2, 6, 7]

    def test_mismatched_config_raises(self):
        with pytest.raises(ValueError, match="must have the same length"):
            Router(
                model="/path/to/model",
                hosts=["h1", "h2"],
                ports=[8080],
                num_gpus=[1, 1],
            )


class TestEndpointPicking:
    """Tests for the endpoint selection logic."""

    def test_picks_least_congested(self):
        router = Router(
            model="/path/to/model",
            hosts=["h1", "h2", "h3"],
            ports=[8080, 8081, 8082],
            num_gpus=[1, 1, 1],
        )
        router.num_running_requests = [5, 2, 8]
        picked = router._pick_endpoint(range(3))
        assert picked == 1

    def test_picks_from_subset(self):
        router = Router(
            model="/path/to/model",
            hosts=["h1", "h2", "h3"],
            ports=[8080, 8081, 8082],
            num_gpus=[1, 1, 1],
        )
        router.num_running_requests = [0, 5, 2]
        # Only consider engines 1 and 2 (skipping prefill engine 0)
        picked = router._pick_endpoint(range(1, 3))
        assert picked == 2

    def test_empty_endpoints_raises(self):
        router = Router(
            model="/path/to/model",
            hosts=["h1"],
            ports=[8080],
            num_gpus=[1],
        )
        with pytest.raises(RuntimeError, match="No valid endpoint"):
            router._pick_endpoint([])


class TestCustomRouter:
    """Tests for the CustomRouter class."""

    def test_is_router_subclass(self):
        assert issubclass(CustomRouter, Router)

    def test_init(self):
        router = CustomRouter(
            model="/path/to/model",
            hosts=["h1", "h2"],
            ports=[8080, 8081],
            num_gpus=[1, 1],
        )
        assert router.num_servers == 2
