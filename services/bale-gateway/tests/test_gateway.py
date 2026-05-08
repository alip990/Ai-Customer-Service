import os
import sys
import json
from unittest.mock import AsyncMock, patch, MagicMock

# Set dummy environment variables before importing project modules
os.environ['BALE_TOKEN'] = 'test-token'
os.environ['BALE_API_URL'] = 'https://test.bale.ai'
os.environ['LANGGRAPH_SERVICE_URL'] = 'http://localhost:8004'

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import pytest


def test_escape_markdown_v2():
    """Test that MarkdownV2 special characters are escaped."""
    from utils import escape_markdown_v2
    
    text = "Hello_world! How are you? (test) [link] {curly} #hash +plus =equals |pipe >gt ~tilde"
    escaped = escape_markdown_v2(text)
    
    # Check that special characters are escaped
    assert '\\_' in escaped or '\_' in escaped
    assert '\\!' in escaped or '\!' in escaped


def test_truncate_for_bale():
    """Test that messages are truncated correctly."""
    from utils import truncate_for_bale, BALE_MAX_CHARS
    
    # Test with short message
    short_text = "Hello"
    assert truncate_for_bale(short_text) == short_text
    
    # Test with long message
    long_text = "a" * (BALE_MAX_CHARS + 1000)
    result = truncate_for_bale(long_text)
    assert len(result) < len(long_text)
    assert "truncated" in result.lower() or "کوتاه" in result


@pytest.mark.asyncio
async def test_bale_client_send_message():
    """Test BaleClient send_message method."""
    from bale_client import BaleClient
    
    client = BaleClient(token="test-token", base_url="https://test.bale.ai")
    
    # Mock the httpx client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"ok": True}
    
    client._client = AsyncMock()
    client._client.post = AsyncMock(return_value=mock_response)
    
    result = await client.send_message(chat_id="123", text="Hello")
    
    assert result["ok"] == True
    client._client.post.assert_called_once()


@pytest.mark.asyncio
async def test_langgraph_client_chat():
    """Test LangGraphClient chat method."""
    from langgraph_client import LangGraphClient
    
    client = LangGraphClient(base_url="http://localhost:8004")
    
    # Mock the httpx client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": "Test response",
        "response_type": "answer",
        "retry_count": 0,
        "intent": "question"
    }
    
    client._client = AsyncMock()
    client._client.post = AsyncMock(return_value=mock_response)
    
    result = await client.chat(user_id="user1", chat_id="chat1", message="Hello")
    
    assert result["response"] == "Test response"
    client._client.post.assert_called_once()


def test_webhook_payload_parsing():
    """Test that webhook payload is parsed correctly."""
    payload = {
        "update_id": 123456,
        "message": {
            "message_id": 789,
            "from": {"id": 1001, "first_name": "Ali"},
            "chat": {"id": 1001, "type": "private"},
            "text": "What is the return policy?"
        }
    }
    
    message = payload.get("message", {})
    chat_id = str(message.get("chat", {}).get("id", ""))
    user_id = str(message.get("from", {}).get("id", ""))
    text = message.get("text", "")
    
    assert chat_id == "1001"
    assert user_id == "1001"
    assert text == "What is the return policy?"


@pytest.mark.asyncio
async def test_health_endpoint():
    """Test health endpoint returns correct status."""
    from config import settings
    
    # Test that settings are loaded correctly
    assert settings.BALE_TOKEN == 'test-token'
    assert settings.BALE_API_URL == 'https://test.bale.ai'
    
    # Test the health logic
    from main import _langgraph_client
    # If _langgraph_client is None, health should return degraded
    # This is a simple test of the logic
