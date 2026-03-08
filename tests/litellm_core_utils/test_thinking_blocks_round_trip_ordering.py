"""
Regression test for https://github.com/BerriAI/litellm/issues/23047

When Claude performs multiple web searches with extended thinking, the
response content array interleaves thinking blocks with server_tool_use /
web_search_tool_result blocks.  On round-trip, anthropic_messages_pt()
must preserve this interleaving, otherwise Anthropic rejects the request
with "thinking blocks cannot be modified".

The fix stores only the content block *type ordering* metadata (not raw
content) so that litellm transformations (cache points, etc.) still apply.
"""

import sys
import os

import pytest

sys.path.insert(0, os.path.abspath("."))

from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt


def _make_interleaved_assistant_message():
    """
    Simulate an OpenAI-format assistant message that originated from an
    Anthropic response with interleaved thinking + server_tool_use +
    web_search_tool_result blocks.

    The original Anthropic content order was:
      [thinking_1, server_tool_use_1, web_search_result_1,
       thinking_2, text_1, server_tool_use_2, web_search_result_2]

    content_block_order stores only type+identity metadata (no raw
    content), so litellm cache points and other transformations are
    preserved during reconstruction.
    """
    return {
        "role": "assistant",
        "content": "Here are the results so far.",
        "thinking_blocks": [
            {
                "type": "thinking",
                "thinking": "Let me search for fast.ai news first.",
                "signature": "sig_1_abc",
            },
            {
                "type": "thinking",
                "thinking": "Now let me search for answer.ai news.",
                "signature": "sig_2_def",
            },
        ],
        "tool_calls": [
            {
                "id": "srvtoolu_001",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": '{"query": "fast.ai latest news"}',
                },
            },
            {
                "id": "srvtoolu_002",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": '{"query": "answer.ai latest news"}',
                },
            },
        ],
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me search for fast.ai news first.",
                    "signature": "sig_1_abc",
                },
                {
                    "type": "thinking",
                    "thinking": "Now let me search for answer.ai news.",
                    "signature": "sig_2_def",
                },
            ],
            "web_search_results": [
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_001",
                    "content": [{"type": "web_search_result", "url": "https://fast.ai", "title": "fast.ai"}],
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_002",
                    "content": [{"type": "web_search_result", "url": "https://answer.ai", "title": "answer.ai"}],
                },
            ],
            # Only type+identity metadata — NOT raw content
            "content_block_order": [
                {"type": "thinking"},
                {"type": "server_tool_use", "id": "srvtoolu_001"},
                {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_001"},
                {"type": "thinking"},
                {"type": "text"},
                {"type": "server_tool_use", "id": "srvtoolu_002"},
                {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_002"},
            ],
        },
    }


def test_content_block_order_reordering():
    """
    When provider_specific_fields contains 'content_block_order' metadata,
    anthropic_messages_pt() must reorder the reconstructed blocks to match
    the original interleaving — without bypassing litellm's processing.
    """
    messages = [
        {"role": "user", "content": "Search the web for news about fast.ai and answer.ai"},
        _make_interleaved_assistant_message(),
        {"role": "user", "content": "Now search for news about solveit"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    # Find the assistant message
    assistant_msgs = [m for m in result if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1

    content = assistant_msgs[0]["content"]

    # Extract the type sequence
    type_sequence = [block["type"] for block in content]

    # The order must match the original Anthropic response:
    # thinking, server_tool_use, web_search_tool_result,
    # thinking, text, server_tool_use, web_search_tool_result
    expected = [
        "thinking",
        "server_tool_use",
        "web_search_tool_result",
        "thinking",
        "text",
        "server_tool_use",
        "web_search_tool_result",
    ]
    assert type_sequence == expected, (
        f"Content block ordering is wrong.\n"
        f"Expected: {expected}\n"
        f"Got:      {type_sequence}"
    )


def test_thinking_blocks_not_duplicated():
    """
    When content_block_order reordering is applied, thinking blocks must
    appear exactly twice — not duplicated by both the top-level
    thinking_blocks field and the reordering.
    """
    messages = [
        {"role": "user", "content": "Search for news"},
        _make_interleaved_assistant_message(),
        {"role": "user", "content": "Follow up"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-6", llm_provider="anthropic")
    assistant_msgs = [m for m in result if m["role"] == "assistant"]
    content = assistant_msgs[0]["content"]

    thinking_blocks = [b for b in content if b.get("type") == "thinking"]
    assert len(thinking_blocks) == 2


def test_fallback_without_content_block_order():
    """
    When provider_specific_fields does NOT contain 'content_block_order'
    (e.g. message from a non-Anthropic provider), the existing
    reconstruction logic must still work unchanged.
    """
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "I will help you.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "The user wants help.",
                    "signature": "sig_abc",
                },
            ],
            "tool_calls": None,
            "provider_specific_fields": {
                "citations": None,
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": "The user wants help.",
                        "signature": "sig_abc",
                    },
                ],
            },
        },
        {"role": "user", "content": "Thanks"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-6", llm_provider="anthropic")
    assistant_msgs = [m for m in result if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1

    content = assistant_msgs[0]["content"]
    type_sequence = [block["type"] for block in content]

    # Without content_block_order, existing logic prepends thinking blocks,
    # then adds text
    assert "thinking" in type_sequence
    assert "text" in type_sequence


def test_text_only_response_no_content_block_order():
    """Text-only responses should not store content_block_order."""
    import litellm
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    config = AnthropicConfig()

    completion_response = {
        "id": "msg_text_only",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello, how can I help?"}],
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }

    class FakeResponse:
        def json(self):
            return completion_response
        headers = {}
        status_code = 200
        text = "{}"

    class FakeLogger:
        model_call_details = {}
        def post_call(self, **kwargs):
            pass

    result = config.transform_response(
        model="claude-sonnet-4-6",
        raw_response=FakeResponse(),
        model_response=litellm.ModelResponse(),
        logging_obj=FakeLogger(),
        request_data={},
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        api_key="test-key",
        json_mode=False,
    )

    provider = result.choices[0].message.provider_specific_fields or {}
    assert "content_block_order" not in provider, (
        "text-only responses should not carry content_block_order"
    )


def test_single_server_tool_use_no_content_block_order():
    """
    When there's thinking blocks but only a single server_tool_use,
    content_block_order should NOT be stored (per jph00's feedback:
    ordering is only needed with thinking + >1 server_tool_use).
    """
    import litellm
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    config = AnthropicConfig()

    completion_response = {
        "id": "msg_single_tool",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "thinking",
                "thinking": "Let me search for this.",
                "signature": "sig_abc",
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_001",
                "name": "web_search",
                "input": {"query": "test"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_001",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com",
                        "title": "Example",
                        "encrypted_content": "enc_abc",
                    }
                ],
            },
            {"type": "text", "text": "Here is the result."},
        ],
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    class FakeResponse:
        def json(self):
            return completion_response
        headers = {}
        status_code = 200
        text = "{}"

    class FakeLogger:
        model_call_details = {}
        def post_call(self, **kwargs):
            pass

    result = config.transform_response(
        model="claude-sonnet-4-6",
        raw_response=FakeResponse(),
        model_response=litellm.ModelResponse(),
        logging_obj=FakeLogger(),
        request_data={},
        messages=[{"role": "user", "content": "Search for test"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        api_key="test-key",
        json_mode=False,
    )

    provider = result.choices[0].message.provider_specific_fields or {}
    assert "content_block_order" not in provider, (
        "single server_tool_use with thinking should not need content_block_order"
    )


def test_cache_control_preserved_with_reordering():
    """
    Verify that litellm's cache_control additions on text blocks are
    preserved after reordering — proving we don't bypass litellm's
    processing pipeline.
    """
    msg = _make_interleaved_assistant_message()
    # Simulate litellm adding cache_control to the text content
    msg["content"] = [
        {
            "type": "text",
            "text": "Here are the results so far.",
            "cache_control": {"type": "ephemeral"},
        }
    ]

    messages = [
        {"role": "user", "content": "Search for news"},
        msg,
        {"role": "user", "content": "Follow up"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-6", llm_provider="anthropic")
    assistant_msgs = [m for m in result if m["role"] == "assistant"]
    content = assistant_msgs[0]["content"]

    text_blocks = [b for b in content if b.get("type") == "text"]
    assert len(text_blocks) >= 1
    # The cache_control from litellm processing must survive reordering
    assert any(
        b.get("cache_control") == {"type": "ephemeral"} for b in text_blocks
    ), "cache_control was lost during reordering — litellm processing is being bypassed"
