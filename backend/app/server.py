"""
SeaPayServer implements the ChatKitServer interface for the SeaPay hotel booking assistant.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from agents import Agent, Runner
from chatkit.agents import stream_agent_response
from chatkit.server import ChatKitServer
from chatkit.types import (
    Action,
    HiddenContextItem,
    ThreadItem,
    ThreadMetadata,
    ThreadStreamEvent,
    UserMessageItem,
    WidgetItem,
)
from pydantic import TypeAdapter

from .agents import seapay_agent as seapay_agent_module
from .agents.seapay_agent import SeaPayContext, seapay_agent
from .memory_store import MemoryStore
from .request_context import RequestContext
from .thread_item_converter import SeaPayThreadItemConverter

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SeaPayServer(ChatKitServer[RequestContext]):
    """ChatKit server wired up with the SeaPay hotel booking assistant."""

    def __init__(self) -> None:
        self.store: MemoryStore = MemoryStore()
        super().__init__(self.store)
        self.thread_item_converter = SeaPayThreadItemConverter()

    # -- Required overrides ----------------------------------------------------
    async def respond(
        self,
        thread: ThreadMetadata,
        item: UserMessageItem | None,
        context: RequestContext,
    ) -> AsyncIterator[ThreadStreamEvent]:
        items_page = await self.store.load_thread_items(
            thread.id,
            after=None,
            limit=20,
            order="desc",
            context=context,
        )
        items = list(reversed(items_page.data))

        # Log what items we're loading (including hidden context)
        item_types = [f"{getattr(item, 'type', 'unknown')}:{getattr(item, 'role', 'N/A')}" for item in items]
        logger.info("Loading %d thread items for agent: %s", len(items), item_types)

        input_items = await self.thread_item_converter.to_agent_input(items)

        agent, agent_context = self._select_agent(thread, item, context)

        result = Runner.run_streamed(agent, input_items, context=agent_context)

        # Collect all events first so we can analyze the run
        events_to_yield = []

        async for event in stream_agent_response(agent_context, result):
            events_to_yield.append(event)
            yield event

        # After streaming completes, analyze the run and save hidden context about what happened
        # This helps the supervisor remember what child agents were called in the next API call
        await self._save_run_context(thread.id, events_to_yield, context)

    async def action(
        self,
        thread: ThreadMetadata,
        action: Action[str, Any],
        sender: WidgetItem | None,
        context: RequestContext,
    ) -> AsyncIterator[ThreadStreamEvent]:
        """
        Handle custom widget actions.

        For hotel selection actions, create a user message and process it through the agent.
        """
        action_type = action.type
        payload = action.payload or {}

        # Handle hotel selection actions
        if action_type in ("select_hotel", "hotels.select_hotel"):
            hotel_id = payload.get("id")
            hotel_name = payload.get("hotelName")
            options = payload.get("options", [])

            # Find hotel name from options if not directly provided
            if not hotel_name and hotel_id and isinstance(options, list):
                for hotel in options:
                    if isinstance(hotel, dict) and hotel.get("id") == hotel_id:
                        hotel_name = hotel.get("hotelName")
                        break

            if hotel_name:
                user_message = f"I want to reserve {hotel_name}"
                # Explicitly log the user's selection to the chat before processing
                user_item_dict: UserMessageItem = {
                    "type": "user_message",
                    "id": str(uuid.uuid4()),
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_message}],
                    "thread_id": thread.id,
                    "created_at": datetime.now(timezone.utc),
                    "inference_options": {},
                }
                thread_item_adapter = TypeAdapter(ThreadItem)
                user_item = thread_item_adapter.validate_python(user_item_dict)
                
                # Save the message to the store
                await self.store.add_thread_item(thread.id, user_item, context)
                
                # Yield the user message event so it appears in the chat
                # Use TypeAdapter to properly construct the Pydantic model
                event_adapter = TypeAdapter(ThreadStreamEvent)
                event = event_adapter.validate_python({
                    "type": "thread.item.added",
                    "item": user_item,
                })
                yield event
                
                # Now process the message through the agent
                async for event in self.respond(thread, user_item, context):
                    yield event
                return

        # Handle "show more hotels" action
        elif action_type == "hotels.more_hotels":
            user_message = "Show me more hotels"
            async for event in self._process_user_message(thread, user_message, context):
                yield event
            return
        
        # Handle approval/rejection actions from the approval widget
        elif action_type == "request.approve":
            logger.info("User APPROVED tool call - setting approval_result to True")
            seapay_agent_module.approval_result = True
            if seapay_agent_module.approval_event is not None:
                seapay_agent_module.approval_event.set()
            else:
                logger.warning("Approval event is None - no pending approval request")
            return

        elif action_type == "request.reject":
            logger.info("User REJECTED tool call - setting approval_result to False")
            seapay_agent_module.approval_result = False
            if seapay_agent_module.approval_event is not None:
                seapay_agent_module.approval_event.set()
            else:
                logger.warning("Approval event is None - no pending approval request")
            return

    async def to_message_content(self, _input: Any) -> Any:
        """File attachments are not supported."""
        raise RuntimeError("File attachments are not supported in this demo.")

    # -- Helpers ----------------------------------------------------
    async def _save_run_context(
        self,
        thread_id: str,
        events: list[ThreadStreamEvent],
        context: RequestContext,
    ) -> None:
        """
        Analyze the agent run and save hidden context about what happened.
        This preserves information about which agents were called and what they returned,
        so the supervisor has context in the next API call.
        """
        context_notes = []

        for event in events:
            if hasattr(event, 'type') and event.type == 'thread.item.added':
                event_item = event.item
                if hasattr(event_item, 'role') and event_item.role == 'assistant':
                    if hasattr(event_item, 'content'):
                        for content_item in event_item.content:
                            if hasattr(content_item, 'text'):
                                text = content_item.text

                                # Detect reserve_agent was called and returned payment required
                                if 'payment is required' in text.lower() or 'payment should be made' in text.lower():
                                    context_notes.append("Agent 'Reserve Hotel' was called and returned: Payment required (HTTP 402)")

                                # Detect check_availability_agent was called
                                elif 'found' in text.lower() and 'hotel' in text.lower() and 'options' in text.lower():
                                    context_notes.append("Agent 'Check Hotel Availability' was called and returned hotel results")

                                # Detect payment_agent completed successfully
                                elif 'reservation confirmed' in text.lower() or 'payment was automatically processed' in text.lower():
                                    context_notes.append("Agent 'Make Payment' was called and payment was successful")

        # Only save hidden context if we detected agent activity
        if context_notes:
            hidden_context_text = "\n".join(f"[CONTEXT] {note}" for note in context_notes)
            hidden_item = HiddenContextItem(
                id=str(uuid.uuid4()),
                content=hidden_context_text,
                thread_id=thread_id,
                created_at=datetime.now(timezone.utc),
            )
            await self.store.add_thread_item(thread_id, hidden_item, context)
            logger.info("Saved hidden context for thread %s: %s", thread_id, context_notes)

    async def _process_user_message(
        self,
        thread: ThreadMetadata,
        message_text: str,
        context: RequestContext,
    ) -> AsyncIterator[ThreadStreamEvent]:
        """
        Create a user message from text and process it through the agent.

        Args:
            thread: The thread metadata
            message_text: The user message text
            context: The request context

        Yields:
            ThreadStreamEvent: Events from processing the message
        """
        user_item_dict: UserMessageItem = {
            "type": "user_message",
            "id": str(uuid.uuid4()),
            "role": "user",
            "content": [{"type": "input_text", "text": message_text}],
            "thread_id": thread.id,
            "created_at": datetime.now(timezone.utc),
            "inference_options": {},
        }
        # Convert dict to ThreadItem using TypeAdapter (since ThreadItem is a Union)
        thread_item_adapter = TypeAdapter(ThreadItem)
        user_item = thread_item_adapter.validate_python(user_item_dict)

        # Save the message to the store
        await self.store.add_thread_item(thread.id, user_item, context)

        # Yield the user message event so it appears in the chat
        event_adapter = TypeAdapter(ThreadStreamEvent)
        user_event = event_adapter.validate_python({
            "type": "thread.item.added",
            "item": user_item,
        })
        yield user_event

        # Process the message through the agent
        async for event in self.respond(thread, user_item, context):
            yield event

    def _select_agent(
        self,
        thread: ThreadMetadata,
        item: UserMessageItem | None,
        context: RequestContext,
    ) -> tuple[Agent, SeaPayContext]:
        """
        Select the appropriate agent for this thread.

        All conversations are routed to the SeaPay hotel booking agent.
        """
        seapay_context = SeaPayContext(
            thread=thread,
            store=self.store,
            request_context=context,
        )
        return seapay_agent, seapay_context


def create_chatkit_server() -> SeaPayServer | None:
    """Return a configured ChatKit server instance if dependencies are available."""
    return SeaPayServer()
