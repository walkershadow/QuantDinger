"""Regression coverage for GPT-5 and provider-default generation parameters."""
import json
from unittest.mock import Mock

import pytest

from app.services.llm import LLMProvider, LLMService


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model,base_url,completion_limit", [
    ("gpt-5.4", "https://api.openai.com/v1", True),
    ("gpt-5.4-2026-03-05", "https://api.openai.com/v1", True),
    ("gpt-5-mini", "https://api.openai.com/v1", True),
    ("gpt-4.1-mini", "https://api.openai.com/v1", True),
    ("gpt-4o-mini", "https://api.openai.com/v1", True),
    ("openai/gpt-5.4", "https://openrouter.ai/api/v1", True),
    ("gpt-5.4", "https://api.atlascloud.ai/v1", False),
    ("gpt-5.4", "https://gateway.example/v1", False),
    ("deepseek-chat", "https://api.deepseek.com/v1", False),
    ("grok-4", "https://api.x.ai/v1", False),
])
def test_request_parameters_and_response(monkeypatch, stream, model, base_url, completion_limit):
    service = LLMService(provider="openai")
    monkeypatch.setattr(service, "get_max_tokens", lambda: 2048)
    response = Mock(status_code=200, headers={})
    response.json.return_value = {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
    response.iter_lines.return_value = iter([
        'data: ' + json.dumps({"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}),
        '', 'data: [DONE]', '',
    ])
    post = Mock(return_value=response)
    monkeypatch.setattr(service, "_llm_post", post)
    args = ([{"role": "user", "content": "Reply OK"}], model, 0.7, "test-key", base_url, 30)
    if stream:
        assert ''.join(service._stream_openai_compatible(*args, provider=LLMProvider.OPENAI)) == "OK"
    else:
        assert service._call_openai_compatible(*args) == "OK"
    data = post.call_args.kwargs["json_payload"]
    assert data["model"] == model
    assert data["messages"] == args[0]
    assert "temperature" not in data
    if completion_limit:
        assert data["max_completion_tokens"] == 2048
        assert "max_tokens" not in data
    else:
        assert data["max_tokens"] == 2048
        assert "max_completion_tokens" not in data
    if stream:
        assert data["stream"] is True
    elif "atlascloud" not in base_url:
        assert data["response_format"] == {"type": "json_object"}
