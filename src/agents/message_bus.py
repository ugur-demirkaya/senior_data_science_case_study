from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from loguru import logger
from typing import Any, Callable


class MessageType(str, Enum):
    TASK = "task"
    RESULT = "result"
    DELEGATE = "delegate"
    QUERY = "query"
    BROADCAST = "broadcast"
    ERROR = "error"


@dataclass
class Message:
    sender: str
    receiver: str
    msg_type: MessageType
    payload: dict[str, Any]
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    priority: int = 0

    def reply(self, msg_type: MessageType, payload: dict[str, Any]) -> Message:
        return Message(
            sender=self.receiver,
            receiver=self.sender,
            msg_type=msg_type,
            payload=payload,
            parent_id=self.message_id,
        )


class MessageBus:
    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = {}
        self._history: list[Message] = []

    def subscribe(self, agent_name: str, handler: Callable[[Message], Message | None]) -> None:
        if agent_name not in self._subscribers:
            self._subscribers[agent_name] = []
        self._subscribers[agent_name].append(handler)
        logger.debug(f"MessageBus: {agent_name} subscribed")

    def unsubscribe(self, agent_name: str) -> None:
        self._subscribers.pop(agent_name, None)

    def publish(self, message: Message) -> list[Message]:
        self._history.append(message)
        receivers = self._resolve_receivers(message)
        responses: list[Message] = []

        for receiver_name in receivers:
            handlers = self._subscribers.get(receiver_name, [])
            for handler in handlers:
                try:
                    response = handler(message)
                    if response is not None:
                        self._history.append(response)
                        responses.append(response)
                except Exception as e:
                    logger.error(f"MessageBus: handler error for {receiver_name}: {e}")
                    error_msg = Message(
                        sender=receiver_name,
                        receiver=message.sender,
                        msg_type=MessageType.ERROR,
                        payload={"error": str(e), "original_msg_id": message.message_id},
                        parent_id=message.message_id,
                    )
                    self._history.append(error_msg)
                    responses.append(error_msg)

        logger.debug(
            f"MessageBus: {message.sender} -> {receivers} "
            f"({message.msg_type.value}) => {len(responses)} responses"
        )
        return responses

    def send(self, sender: str, receiver: str, msg_type: MessageType,
             payload: dict[str, Any], priority: int = 0) -> list[Message]:
        message = Message(
            sender=sender,
            receiver=receiver,
            msg_type=msg_type,
            payload=payload,
            priority=priority,
        )
        return self.publish(message)

    def broadcast(self, sender: str, msg_type: MessageType,
                  payload: dict[str, Any]) -> list[Message]:
        message = Message(
            sender=sender,
            receiver="*",
            msg_type=msg_type,
            payload=payload,
        )
        return self.publish(message)

    def get_history(self, agent_name: str | None = None,
                    msg_type: MessageType | None = None,
                    limit: int = 50) -> list[Message]:
        msgs = self._history
        if agent_name:
            msgs = [m for m in msgs if m.sender == agent_name or m.receiver == agent_name]
        if msg_type:
            msgs = [m for m in msgs if m.msg_type == msg_type]
        return msgs[-limit:]

    def _resolve_receivers(self, message: Message) -> list[str]:
        if message.receiver == "*":
            return [name for name in self._subscribers if name != message.sender]
        if message.receiver in self._subscribers:
            return [message.receiver]
        logger.warning(f"MessageBus: no subscriber for {message.receiver}")
        return []

    def reset(self) -> None:
        self._history.clear()
