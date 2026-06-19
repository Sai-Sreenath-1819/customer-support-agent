from unittest.mock import AsyncMock, PropertyMock, patch

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types
from google.genai.types import Candidate, Content, GenerateContentResponse, Part

from app.agent import app


def event_contains_text(events, expected_text: str) -> bool:
    for event in events:
        if event.output and expected_text in str(event.output):
            return True
        if event.content and event.content.parts:
            text = "".join(part.text for part in event.content.parts if part.text)
            if expected_text in text:
                return True
    return False


@pytest.mark.asyncio
async def test_shipping_query_routing():
    # Setup mock responses using real SDK types
    mock_classifier_response = GenerateContentResponse(
        model_version="mock-version",
        candidates=[
            Candidate(
                content=Content(
                    role="model",
                    parts=[Part.from_text(text='{"is_shipping_related": true}')],
                ),
                finish_reason="STOP",
            )
        ],
    )

    mock_faq_response = GenerateContentResponse(
        model_version="mock-version",
        candidates=[
            Candidate(
                content=Content(
                    role="model",
                    parts=[
                        Part.from_text(
                            text="Shipping costs depend on the weight and destination."
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
    )

    # Create mock methods
    async def mock_generate_content(*args, **kwargs):
        config = kwargs.get("config")
        if config and config.response_schema:
            return mock_classifier_response
        return mock_faq_response

    async def mock_generate_content_stream(*args, **kwargs):
        config = kwargs.get("config")
        if config and config.response_schema:
            yield mock_classifier_response
        else:
            yield mock_faq_response

    # Patch Gemini's api_client property
    with patch(
        "google.adk.models.Gemini.api_client", new_callable=PropertyMock
    ) as mock_api_client_prop:
        mock_client = AsyncMock()
        mock_api_client_prop.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=mock_generate_content
        )
        mock_client.aio.models.generate_content_stream = mock_generate_content_stream

        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(
            app_name="app", user_id="test_user"
        )

        events = []
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text="How much to ship?")]
            ),
        ):
            events.append(event)

        assert len(events) > 0
        assert event_contains_text(events, "Shipping costs depend on the weight")


@pytest.mark.asyncio
async def test_unrelated_query_routing():
    # Setup mock response using real SDK types
    mock_classifier_response = GenerateContentResponse(
        model_version="mock-version",
        candidates=[
            Candidate(
                content=Content(
                    role="model",
                    parts=[Part.from_text(text='{"is_shipping_related": false}')],
                ),
                finish_reason="STOP",
            )
        ],
    )

    async def mock_generate_content(*args, **kwargs):
        config = kwargs.get("config")
        if config and config.response_schema:
            return mock_classifier_response
        return mock_classifier_response

    async def mock_generate_content_stream(*args, **kwargs):
        config = kwargs.get("config")
        if config and config.response_schema:
            yield mock_classifier_response
        else:
            yield mock_classifier_response

    # Patch Gemini's api_client property
    with patch(
        "google.adk.models.Gemini.api_client", new_callable=PropertyMock
    ) as mock_api_client_prop:
        mock_client = AsyncMock()
        mock_api_client_prop.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=mock_generate_content
        )
        mock_client.aio.models.generate_content_stream = mock_generate_content_stream

        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(
            app_name="app", user_id="test_user"
        )

        events = []
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text="What is 2+2?")]
            ),
        ):
            events.append(event)

        assert len(events) > 0
        assert event_contains_text(
            events, "I'm sorry, but I can only answer questions related to shipping"
        )
