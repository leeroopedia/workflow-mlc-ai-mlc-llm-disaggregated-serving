"""Tests for the microserving protocol models."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.protocol.microserving import (
    CompletionRequest,
    CompletionResponse,
    PrepRecvRequest,
    PrepRecvResponse,
    RemoteSendRequest,
    StartGenerateRequest,
)
from src.protocol.debug import DisaggConfig, DebugConfig


class TestCompletionRequest:
    """Tests for the base CompletionRequest model."""

    def test_default_values(self):
        req = CompletionRequest()
        assert req.model is None
        assert req.prompt == ""
        assert req.max_tokens == 256
        assert req.stream is True
        assert req.n == 1

    def test_string_prompt(self):
        req = CompletionRequest(prompt="Hello, world!")
        assert req.prompt == "Hello, world!"

    def test_token_list_prompt(self):
        req = CompletionRequest(prompt=[1, 2, 3, 4, 5])
        assert req.prompt == [1, 2, 3, 4, 5]

    def test_serialization_roundtrip(self):
        req = CompletionRequest(
            model="test-model",
            prompt="test prompt",
            temperature=0.7,
            max_tokens=128,
            stream=False,
        )
        data = req.model_dump()
        restored = CompletionRequest.model_validate(data)
        assert restored.model == "test-model"
        assert restored.prompt == "test prompt"
        assert restored.temperature == 0.7


class TestPrepRecvRequest:
    """Tests for the PrepRecvRequest model."""

    def test_required_end_field(self):
        req = PrepRecvRequest(prompt=[1, 2, 3], end=2)
        assert req.end == 2

    def test_negative_end(self):
        req = PrepRecvRequest(prompt=[1, 2, 3, 4, 5], end=-1)
        assert req.end == -1

    def test_extends_completion_request(self):
        req = PrepRecvRequest(
            prompt="test",
            max_tokens=100,
            end=5,
        )
        assert req.max_tokens == 100
        assert req.end == 5

    def test_serialization(self):
        req = PrepRecvRequest(prompt=[1, 2, 3], end=2)
        data = req.model_dump()
        assert "end" in data
        assert data["end"] == 2


class TestPrepRecvResponse:
    """Tests for the PrepRecvResponse model."""

    def test_required_fields(self):
        resp = PrepRecvResponse(
            kv_append_metadata="base64data",
            prefix_matched_length=0,
        )
        assert resp.kv_append_metadata == "base64data"
        assert resp.prefix_matched_length == 0

    def test_prefix_match(self):
        resp = PrepRecvResponse(
            kv_append_metadata="metadata",
            prefix_matched_length=42,
        )
        assert resp.prefix_matched_length == 42


class TestRemoteSendRequest:
    """Tests for the RemoteSendRequest model."""

    def test_required_fields(self):
        req = RemoteSendRequest(
            prompt=[1, 2, 3],
            begin=0,
            end=2,
            kv_addr_info="base64metadata",
            recv_rank=2,
        )
        assert req.begin == 0
        assert req.end == 2
        assert req.kv_addr_info == "base64metadata"
        assert req.recv_rank == 2

    def test_extends_completion_request(self):
        req = RemoteSendRequest(
            prompt="test",
            begin=5,
            end=10,
            kv_addr_info="data",
            recv_rank=0,
        )
        assert req.prompt == "test"
        assert req.stream is True  # Default from CompletionRequest


class TestStartGenerateRequest:
    """Tests for the StartGenerateRequest model."""

    def test_required_begin(self):
        req = StartGenerateRequest(prompt=[1, 2, 3], begin=2)
        assert req.begin == 2

    def test_extends_completion_request(self):
        req = StartGenerateRequest(
            prompt="hello",
            max_tokens=512,
            begin=10,
        )
        assert req.max_tokens == 512
        assert req.begin == 10


class TestDisaggConfig:
    """Tests for the DisaggConfig model."""

    def test_default_values(self):
        config = DisaggConfig()
        assert config.kind is None
        assert config.kv_append_metadata is None
        assert config.kv_window_begin is None
        assert config.kv_window_end is None
        assert config.dst_group_offset is None

    def test_prepare_receive(self):
        config = DisaggConfig(
            kind="prepare_receive",
            kv_window_begin=0,
            kv_window_end=100,
        )
        assert config.kind == "prepare_receive"
        assert config.kv_window_begin == 0
        assert config.kv_window_end == 100

    def test_remote_send(self):
        config = DisaggConfig(
            kind="remote_send",
            kv_window_begin=10,
            kv_window_end=100,
            kv_append_metadata="base64data",
            dst_group_offset=2,
        )
        assert config.kind == "remote_send"
        assert config.dst_group_offset == 2

    def test_start_generation(self):
        config = DisaggConfig(
            kind="start_generation",
            kv_window_begin=99,
        )
        assert config.kind == "start_generation"
        assert config.kv_window_end is None


class TestDebugConfig:
    """Tests for the DebugConfig model."""

    def test_default_values(self):
        config = DebugConfig()
        assert config.ignore_eos is False
        assert config.disagg_config is None

    def test_with_disagg_config(self):
        disagg = DisaggConfig(kind="prepare_receive")
        config = DebugConfig(disagg_config=disagg)
        assert config.disagg_config.kind == "prepare_receive"


class TestCompletionResponse:
    """Tests for the CompletionResponse model."""

    def test_default_values(self):
        resp = CompletionResponse()
        assert resp.id == ""
        assert resp.object == "text_completion"
        assert resp.choices == []

    def test_with_choices(self):
        resp = CompletionResponse(
            id="cmpl-123",
            choices=[
                {"index": 0, "text": "Hello", "finish_reason": "stop"}
            ],
        )
        assert len(resp.choices) == 1
        assert resp.choices[0]["text"] == "Hello"
