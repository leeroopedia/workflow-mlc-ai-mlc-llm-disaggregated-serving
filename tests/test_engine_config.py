"""Tests for the EngineConfig dataclass."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.config import EngineConfig


class TestEngineConfig:
    """Tests for EngineConfig."""

    def test_default_values(self):
        config = EngineConfig()
        assert config.mode == "server"
        assert config.gpu_memory_utilization == 0.8
        assert config.prefix_cache_mode == "disable"
        assert config.speculative_mode == "disable"

    def test_custom_values(self):
        config = EngineConfig(
            model="/path/to/model",
            gpu_memory_utilization=0.9,
            prefix_cache_mode="radix",
            max_num_sequence=64,
        )
        assert config.model == "/path/to/model"
        assert config.gpu_memory_utilization == 0.9
        assert config.prefix_cache_mode == "radix"
        assert config.max_num_sequence == 64

    def test_asjson(self):
        config = EngineConfig(
            model="/path/to/model",
            gpu_memory_utilization=0.8,
        )
        json_str = config.asjson()
        data = json.loads(json_str)
        assert data["model"] == "/path/to/model"
        assert data["gpu_memory_utilization"] == 0.8

    def test_asjson_excludes_none(self):
        config = EngineConfig()
        json_str = config.asjson()
        data = json.loads(json_str)
        assert "model" not in data  # model is None
        assert "mode" in data  # mode has a default value

    def test_validate_gpu_memory(self):
        config = EngineConfig(gpu_memory_utilization=1.5)
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            config.validate()

    def test_validate_zero_memory(self):
        config = EngineConfig(gpu_memory_utilization=0.0)
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            config.validate()

    def test_validate_valid(self):
        config = EngineConfig(gpu_memory_utilization=0.8)
        config.validate()  # Should not raise
