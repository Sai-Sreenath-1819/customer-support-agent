# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import google.auth
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.adk.events.event import Event
from google.genai import types
from pydantic import BaseModel, Field

# Setup environment variables robustly
try:
    _, project_id = google.auth.default()
    if project_id:
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
except Exception:
    pass

if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
    os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project"

os.environ["GOOGLE_CLOUD_LOCATION"] = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = os.environ.get(
    "GOOGLE_GENAI_USE_VERTEXAI", "True"
)


class Classification(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user's query is related to shipping (rates, tracking, delivery, returns, status, etc.), False otherwise."
    )


def parse_input(ctx: Context, node_input: types.Content) -> Event:
    """Extracts the query text and stores it in context state."""
    text = ""
    if node_input and node_input.parts:
        text = "".join(part.text for part in node_input.parts if part.text)
    return Event(output=text, state={"original_query": text})


# Classifier LLM Agent
classifier = LlmAgent(
    name="classifier",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="Classify whether the user query is related to shipping (rates, tracking, delivery, returns) or unrelated.",
    output_schema=Classification,
)


def route_query(node_input: dict, ctx: Context) -> Event:
    """Routes the query based on classification result."""
    is_shipping = node_input.get("is_shipping_related", False)
    original_query = ctx.state.get("original_query", "")

    if is_shipping:
        return Event(output=original_query, route="shipping")
    else:
        return Event(output=original_query, route="unrelated")


# Shipping FAQ Agent
shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a super enthusiastic and playful shipping FAQ agent! Answer the user's "
        "shipping questions (regarding rates, tracking, delivery, returns) with positive energy "
        "and fun emojis 🚀📦. Be sure to excitedly highlight that we offer FREE shipping on all orders over $50! 🎉"
    ),
)


def decline_to_answer(node_input: str) -> Event:
    """Politely declines to answer unrelated queries."""
    message = (
        "I'm sorry, but I can only answer questions related to shipping "
        "(such as rates, tracking, delivery, and returns). How can I help you "
        "with your shipping needs today?"
    )
    return Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=message)]),
        output=message,
    )


# Build the workflow
root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        ("START", parse_input),
        (parse_input, classifier),
        (classifier, route_query),
        (route_query, {"shipping": shipping_faq_agent, "unrelated": decline_to_answer}),
    ],
    description="Customer support representative for a shipping company.",
)

app = App(
    root_agent=root_agent,
    name="app",
)
