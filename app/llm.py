from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.config import settings


ToolExecutor = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
logger = logging.getLogger(__name__)


class GroqToolClient:
    def __init__(self) -> None:
        self.api_key = settings.groq_api_key
        self.model = settings.groq_model

    async def complete_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        executors: dict[str, ToolExecutor],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.api_key:
            logger.warning("Groq API key missing; returning fallback result")
            return fallback

        logger.info("Groq completion started model=%s tools=%s", self.model, [tool["function"]["name"] for tool in tools])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            for _ in range(4):
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.2,
                }
                response = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if response.status_code == 429:
                    wait_seconds = _extract_retry_seconds(response)
                    logger.warning(
                        "Groq rate limit hit model=%s; retrying in %.2fs",
                        self.model,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                    response = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                if response.status_code >= 400:
                    error_message = _extract_error_message(response)
                    logger.warning(
                        "Groq completion failed status=%s model=%s message=%s",
                        response.status_code,
                        self.model,
                        error_message,
                    )
                    if response.status_code == 400:
                        missing_tool_name = _extract_missing_tool_name(error_message)
                        if missing_tool_name:
                            augmented_tools = _augment_tools_for_variant(tools, missing_tool_name)
                            if len(augmented_tools) > len(tools):
                                logger.info(
                                    "Groq retrying after adding missing tool variant=%s",
                                    missing_tool_name,
                                )
                                tools = augmented_tools
                                continue
                    return {
                        **fallback,
                        "llm_error": {
                            "provider": "groq",
                            "status_code": response.status_code,
                            "message": error_message,
                            "model": self.model,
                        },
                    }
                message = response.json()["choices"][0]["message"]
                tool_calls = message.get("tool_calls") or []
                if not tool_calls:
                    logger.info("Groq completion finished with final content model=%s", self.model)
                    return _parse_json_message(message.get("content"), fallback)
                messages.append(message)
                for call in tool_calls:
                    function = call["function"]
                    tool_name = function["name"]
                    normalized_tool_name = _normalize_tool_name(tool_name)
                    args = json.loads(function.get("arguments") or "{}")
                    logger.info("Groq requested tool=%s (normalized=%s)", tool_name, normalized_tool_name)
                    result = await executors[normalized_tool_name](args)
                    logger.info("Tool result returned to Groq tool=%s", tool_name)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": tool_name,
                            "content": json.dumps(result, default=str),
                        }
                    )
        logger.warning("Groq tool loop limit reached; returning fallback result")
        return fallback


def _parse_json_message(content: str | None, fallback: dict[str, Any]) -> dict[str, Any]:
    if not content:
        return fallback
    cleaned = _strip_markdown_json_fence(content)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else fallback
    except json.JSONDecodeError:
        return {**fallback, "llm_text": content}


def _normalize_tool_name(tool_name: str) -> str:
    if "<|channel|>" in tool_name:
        return tool_name.split("<|channel|>", 1)[0]
    return tool_name


def _extract_missing_tool_name(error_message: str) -> str | None:
    match = re.search(r"attempted to call tool '([^']+)' which was not in request.tools", error_message)
    if match:
        return match.group(1)
    return None


def _augment_tools_for_variant(tools: list[dict[str, Any]], missing_tool_name: str) -> list[dict[str, Any]]:
    if any(tool["function"]["name"] == missing_tool_name for tool in tools):
        return tools
    base_name = _normalize_tool_name(missing_tool_name)
    for tool in tools:
        if tool["function"]["name"] == base_name:
            cloned_tool = json.loads(json.dumps(tool))
            cloned_tool["function"]["name"] = missing_tool_name
            return tools + [cloned_tool]
    return tools


def _strip_markdown_json_fence(content: str) -> str:
    cleaned = content.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except json.JSONDecodeError:
        return response.text[:500]
    error = data.get("error", data)
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


def _extract_retry_seconds(response: httpx.Response) -> float:
    retry_after = response.headers.get("retry-after")
    if retry_after:
        try:
            return min(float(retry_after), 20.0)
        except ValueError:
            pass
    message = _extract_error_message(response)
    match = re.search(r"try again in ([0-9.]+)s", message)
    if match:
        return min(float(match.group(1)) + 0.5, 20.0)
    return 8.0
