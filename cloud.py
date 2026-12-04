"""Cloud model provider: Claude via the Anthropic API, with a calculator and optional web search.

One turn streams events (thinking, text, tool calls) to the caller while it runs:

1. Claude answers with adaptive thinking. Its reasoning summaries arrive as
   thinking blocks; the app stores them as <think>...</think> segments in the
   saved response, and the UI shows each one as a collapsible block.
2. Claude has ``calculator`` and ``run_python`` tools and, if TAVILY_API_KEY is
   set, a ``web_search`` tool. When it calls one, the tool runs here and the result goes back to Claude,
   which continues the same turn. The tools live in cloud_tools.py, shared with
   the OpenRouter provider.

Earlier turns are sent as plain text (thinking removed). That keeps conversations
valid when they switch between the local model, Claude, and OpenRouter models: thinking blocks
are tied to the model and conversation that produced them.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import anthropic

from common import utc_now
from config import CloudConfig
from cloud_tools import CloudTools, fill_system_prompt

FALLBACK_BETA = "server-side-fallback-2026-07-01"

class CloudError(RuntimeError):
    """A cloud request failed in a way the user should see (bad key, rate limit, ...)."""


def anthropic_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def _echo_content(content: list) -> list:
    """Assistant content to send back within a turn.

    After a mid-output refusal fallback, thinking and tool_use blocks that appear
    before the last ``fallback`` block must be left out; the fallback block itself
    stays where it was.
    """
    last_fallback = max((i for i, block in enumerate(content) if block.type == "fallback"), default=-1)
    if last_fallback < 0:
        return content
    dropped = {"thinking", "redacted_thinking", "tool_use"}
    return [
        block for i, block in enumerate(content)
        if i >= last_fallback or block.type not in dropped
    ]


CLAUDE_IDENTITY = "You are Claude, an AI model made by Anthropic."


class ClaudeProvider:
    def __init__(self, config: Optional[CloudConfig] = None, tools: Optional[CloudTools] = None):
        self.config = config or CloudConfig()
        self.tools = tools or CloudTools(self.config)
        self._client: Optional[anthropic.Anthropic] = None
        self._lock = threading.Lock()
        self._prompt_template = self.config.system_prompt_path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Clients (created on first use so a missing key only matters for Claude turns)
    # ------------------------------------------------------------------

    def _anthropic(self) -> anthropic.Anthropic:
        with self._lock:
            if self._client is None:
                if not anthropic_configured():
                    raise CloudError(
                        "ANTHROPIC_API_KEY is not set. Add it to the .env file next to "
                        "web_backend.py and restart the server."
                    )
                self._client = anthropic.Anthropic()
            return self._client

    # ------------------------------------------------------------------
    # Request pieces
    # ------------------------------------------------------------------

    def system_prompt(self, enabled_tools: Dict[str, bool]) -> str:
        return fill_system_prompt(self._prompt_template, CLAUDE_IDENTITY, self.tools.prompt(enabled_tools))

    @staticmethod
    def build_messages(question: str, history: Sequence[Tuple[str, str]]) -> List[dict]:
        messages = []
        for user_text, assistant_text in history:
            if user_text.strip() and assistant_text.strip():
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": question})
        return messages

    # ------------------------------------------------------------------
    # One turn
    # ------------------------------------------------------------------

    def stream_turn(
        self,
        question: str,
        history: Sequence[Tuple[str, str]] = (),
        model: Optional[str] = None,
        effort: Optional[str] = None,
    ) -> Iterator[dict]:
        """Yield UI events while answering; the last event is {"type": "final", ...}.

        Event types: thinking_start, thinking (delta), thinking_end, text (delta),
        tool_call, tool_result, fallback, notice, final.
        """
        model = model or self.config.default_model
        if model not in self.config.models:
            raise CloudError(f"Unknown cloud model: {model}")
        effort = effort or self.config.default_effort
        if effort not in self.config.effort_levels:
            raise CloudError(f"Unknown reasoning effort: {effort}")

        client = self._anthropic()
        enabled = self.tools.enabled()
        started_at = utc_now()
        started = time.perf_counter()

        request = {
            "model": model,
            "max_tokens": self.config.max_tokens,
            "system": self.system_prompt(enabled),
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": effort},
            "cache_control": {"type": "ephemeral"},
        }
        if any(enabled.values()):
            request["tools"] = self.tools.claude_tools(enabled)
        if self.config.use_refusal_fallback:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"

        messages = self.build_messages(question, history)
        segments: List[str] = []  # saved response: <think> blocks and text, in order
        thinking_seconds: List[float] = []
        timeline: List[str] = []  # order of "think" segments and "tool" calls, for the UI
        tool_calls: List[dict] = []
        fallbacks: List[dict] = []
        usage_totals: Dict[str, int] = {}
        served_by = model
        stop_reason = None
        refusal = None
        tool_counts: Dict[str, int] = {}
        json_retries = 0
        request_count = 0

        while True:
            request_count += 1
            if request_count > self.tools.max_requests:
                raise CloudError("Claude kept requesting tools; stopping this turn.")
            try:
                response, block_seconds = yield from self._stream_once(client, request, messages)
                json_retries = 0
            except ValueError:
                # Eagerly streamed tool input that the SDK could not parse at all.
                # There is no tool_use id to answer, so re-issue the request (bounded).
                json_retries += 1
                if json_retries > 2:
                    raise CloudError("Claude produced an unreadable tool call.")
                yield {"type": "notice", "text": "Retrying a malformed tool call…"}
                continue

            served_by = response.model or served_by
            stop_reason = response.stop_reason
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                value = getattr(response.usage, key, None)
                if isinstance(value, int):
                    usage_totals[key] = usage_totals.get(key, 0) + value

            for index, block in enumerate(response.content):
                if block.type == "thinking" and block.thinking.strip():
                    segments.append(f"<think>\n{block.thinking.strip()}\n</think>")
                    thinking_seconds.append(block_seconds.get(index, 0.0))
                    timeline.append("think")
                elif block.type == "text" and block.text:
                    segments.append(block.text)
                elif block.type == "fallback":
                    fallbacks.append({
                        "from": getattr(getattr(block, "from_", None), "model", None),
                        "to": getattr(getattr(block, "to", None), "model", None),
                    })

            if stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                refusal = {
                    "category": getattr(details, "category", None),
                    "explanation": getattr(details, "explanation", None),
                }
                break

            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if stop_reason != "tool_use" or not tool_uses:
                break  # end_turn, max_tokens, or a text-only answer

            # Run every requested tool call (in parallel) and answer them in one message.
            results, calls = yield from self.tools.run_batch(
                [(block.name, block.input) for block in tool_uses], tool_counts, enabled, question, model
            )
            tool_calls.extend(calls)
            timeline.extend("tool" for _ in calls)

            messages.append({"role": "assistant", "content": _echo_content(response.content)})
            tool_results = []
            for block, result in zip(tool_uses, results):
                entry = {"type": "tool_result", "tool_use_id": block.id, "content": result["content"]}
                if result["is_error"]:
                    entry["is_error"] = True
                tool_results.append(entry)
            messages.append({"role": "user", "content": tool_results})

        response_text = "\n\n".join(segment.strip() for segment in segments if segment.strip())
        if refusal is not None:
            # A refusal can arrive after partial output; don't present that as an answer.
            category = refusal["category"]
            response_text = (
                "Claude declined to answer this request"
                + (f" (safety category: {category})." if category else ".")
            )
            thinking_seconds = []
            timeline = [entry for entry in timeline if entry == "tool"]
        elif stop_reason == "max_tokens":
            response_text += "\n\n*(The answer was cut off at the output token limit.)*"

        metadata = {
            "timestamp_utc": started_at,
            "duration_seconds": round(time.perf_counter() - started, 6),
            "provider": "anthropic",
            "model_id": model,
            "model_name": self.config.models.get(served_by, served_by),
            "served_by": served_by,
            "effort": effort,
            "stop_reason": stop_reason,
            "thinking_seconds": thinking_seconds,
            "timeline": timeline,
            "web_search_enabled": enabled["web_search"],
            "calculator_enabled": enabled["calculator"],
            "python_enabled": enabled["run_python"],
            "tool_used": bool(tool_calls),
            "tool_calls": tool_calls,
            "fallbacks": fallbacks,
            "refusal": refusal,
            "usage": usage_totals,
            "api_requests": request_count,
            "rag_used": False,
            "rag_matches": [],
        }
        yield {"type": "final", "response": response_text, "metadata": metadata}

    def _stream_once(self, client: anthropic.Anthropic, request: dict, messages: list):
        """Stream one API request, yielding UI events. Returns (final message, {block index: seconds})."""
        block_types: Dict[int, str] = {}
        block_started: Dict[int, float] = {}
        block_seconds: Dict[int, float] = {}
        try:
            with client.beta.messages.stream(messages=messages, **request) as stream:
                for event in stream:
                    if event.type == "content_block_start":
                        kind = event.content_block.type
                        block_types[event.index] = kind
                        block_started[event.index] = time.perf_counter()
                        if kind == "thinking":
                            yield {"type": "thinking_start"}
                        elif kind == "fallback":
                            block = event.content_block
                            yield {
                                "type": "fallback",
                                "from": getattr(getattr(block, "from_", None), "model", None),
                                "to": getattr(getattr(block, "to", None), "model", None),
                            }
                    elif event.type == "content_block_delta":
                        if event.delta.type == "thinking_delta" and event.delta.thinking:
                            yield {"type": "thinking", "text": event.delta.thinking}
                        elif event.delta.type == "text_delta" and event.delta.text:
                            yield {"type": "text", "text": event.delta.text}
                    elif event.type == "content_block_stop":
                        seconds = time.perf_counter() - block_started.get(event.index, time.perf_counter())
                        block_seconds[event.index] = round(seconds, 1)
                        if block_types.get(event.index) == "thinking":
                            yield {"type": "thinking_end", "seconds": round(seconds, 1)}
                return stream.get_final_message(), block_seconds
        except anthropic.AuthenticationError as exc:
            raise CloudError("The Anthropic API rejected ANTHROPIC_API_KEY. Check the key in .env.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise CloudError(f"This API key can't use {request['model']}: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise CloudError(f"Model not found: {request['model']}") from exc
        except anthropic.RateLimitError as exc:
            retry_after = exc.response.headers.get("retry-after")
            hint = f" Try again in {retry_after} s." if retry_after else ""
            raise CloudError(f"Rate limited by the Anthropic API.{hint}") from exc
        except anthropic.BadRequestError as exc:
            raise CloudError(f"The Anthropic API rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise CloudError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise CloudError("Could not reach the Anthropic API. Check your internet connection.") from exc
