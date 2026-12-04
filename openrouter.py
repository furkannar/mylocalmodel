"""Cloud models through OpenRouter (one API key, models from many vendors).

Uses OpenRouter's OpenAI-compatible Chat Completions API over httpx (already
installed as a dependency of the anthropic SDK), streamed as Server-Sent Events.
A turn yields the same UI events as the Claude provider (cloud.py):

- Reasoning text (``delta.reasoning``, or the text inside ``delta.reasoning_details``)
  becomes thinking events and is saved as a <think>...</think> segment.
- If the model supports tools, it gets the shared ``calculator`` and ``run_python`` tools and, with
  TAVILY_API_KEY set, ``web_search`` (cloud_tools.py). Within one turn the assistant message is
  sent back with its ``reasoning_details`` unchanged, which some models require
  to continue after a tool call.

What each model supports (reasoning effort levels, tools, output limit, display
name) comes from OpenRouter's public model catalogue, fetched on first use and
cached.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import httpx

from cloud import CloudError
from common import utc_now
from config import OPENROUTER_PREFIX, CloudConfig, OpenRouterConfig
from cloud_tools import CloudTools, fill_system_prompt

# Every effort value OpenRouter accepts, weakest first (the UI lists them in this order).
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Models whose reasoning is optional but has no effort levels get an on/off switch
# instead ("none" sends reasoning.enabled = false, "on" sends enabled = true).
REASONING_SWITCH = ("none", "on")
ALLOWED_EFFORTS = EFFORT_ORDER + ("on",)
_SLUG = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-:]+$")


def openrouter_configured() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY", "").strip())


def _efforts(entry: Optional[dict]) -> Tuple[List[str], Optional[str]]:
    """(selectable effort levels, model default) from a catalogue entry.

    No ``reasoning`` object means no reasoning control. One without
    ``supported_efforts`` means the effort can't be chosen, so optional reasoning
    gets an on/off switch. ``supported_efforts: null`` means every level works.
    """
    reasoning = (entry or {}).get("reasoning")
    if not isinstance(reasoning, dict):
        return [], None
    if "supported_efforts" not in reasoning:
        if reasoning.get("mandatory"):
            return [], None  # always reasons; nothing to choose
        return list(REASONING_SWITCH), "none" if reasoning.get("default_enabled") is False else "on"
    supported = reasoning.get("supported_efforts")
    levels = list(EFFORT_ORDER) if supported is None else [e for e in EFFORT_ORDER if e in supported]
    if reasoning.get("mandatory"):
        levels = [e for e in levels if e != "none"]
    default = reasoning.get("default_effort")
    if default not in levels:
        default = "medium" if "medium" in levels else (levels[-1] if levels else None)
    return levels, default


def _merge_reasoning_details(merged: List[dict], pieces: Sequence[dict]) -> None:
    """Concatenate streamed reasoning_details chunks into complete entries, in order."""
    for piece in pieces:
        if not isinstance(piece, dict):
            continue
        target = None
        if piece.get("index") is not None:
            target = next((m for m in merged if m.get("index") == piece["index"]), None)
        if target is None:
            merged.append(dict(piece))
            continue
        for key, value in piece.items():
            if key in ("text", "summary", "data") and isinstance(value, str):
                target[key] = target.get(key, "") + value
            elif value is not None:
                target[key] = value


def _details_text(pieces: Sequence[dict]) -> str:
    return "".join(
        piece.get("text") or piece.get("summary") or ""
        for piece in pieces
        if isinstance(piece, dict) and piece.get("type") in ("reasoning.text", "reasoning.summary")
    )


class OpenRouterProvider:
    def __init__(
        self,
        config: Optional[OpenRouterConfig] = None,
        cloud_config: Optional[CloudConfig] = None,
        tools: Optional[CloudTools] = None,
    ):
        self.config = config or OpenRouterConfig()
        self.cloud_config = cloud_config or CloudConfig()
        self.tools = tools or CloudTools(self.cloud_config)
        self._http: Optional[httpx.Client] = None
        self._lock = threading.Lock()
        self._catalogue: Optional[Dict[str, dict]] = None
        self._catalogue_expires = 0.0
        self.catalogue_error: Optional[str] = None
        self._prompt_template = self.cloud_config.system_prompt_path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # HTTP client and model catalogue
    # ------------------------------------------------------------------

    def _client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                if not openrouter_configured():
                    raise CloudError(
                        "OPENROUTER_API_KEY is not set. Add it to the .env file next to "
                        "web_backend.py and restart the server."
                    )
                self._http = httpx.Client(
                    base_url=self.config.base_url,
                    headers={
                        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}",
                        "X-OpenRouter-Title": self.config.app_title,
                    },
                    timeout=httpx.Timeout(15.0, read=self.config.read_timeout_seconds),
                )
            return self._http

    def catalogue(self) -> Optional[Dict[str, dict]]:
        """OpenRouter's model list ({id: entry}), cached. None if it couldn't be fetched."""
        if not openrouter_configured():
            return None
        with self._lock:
            fresh = time.monotonic() < self._catalogue_expires
        if fresh:
            return self._catalogue
        try:
            response = self._client().get("/models")
            response.raise_for_status()
            entries = response.json().get("data") or []
            catalogue = {entry["id"]: entry for entry in entries if isinstance(entry, dict) and entry.get("id")}
            with self._lock:
                self._catalogue = catalogue
                self._catalogue_expires = time.monotonic() + self.config.catalogue_ttl_seconds
                self.catalogue_error = None
        except (httpx.HTTPError, ValueError, CloudError) as exc:
            with self._lock:
                # Keep any older copy; try again in a minute.
                self._catalogue_expires = time.monotonic() + 60
                self.catalogue_error = f"Could not load the OpenRouter model list: {exc}"
            print(self.catalogue_error)
        return self._catalogue

    def favorite_slugs(self) -> List[str]:
        configured = os.environ.get("OPENROUTER_MODELS", "").strip()
        if configured:
            slugs = [slug.strip() for slug in configured.split(",") if slug.strip()]
        else:
            slugs = list(self.config.models)
        default = self.config.default_model
        if default:
            slugs = [default] + [slug for slug in slugs if slug != default]
        return slugs

    def model_info(self, slug: str, catalogue: Optional[Dict[str, dict]] = None) -> dict:
        """What the UI and a request need to know about one model."""
        if catalogue is None:
            catalogue = self.catalogue()
        entry = (catalogue or {}).get(slug)
        efforts, default_effort = _efforts(entry)
        pricing = (entry or {}).get("pricing") or {}

        def per_million(key):
            try:
                value = float(pricing.get(key))
            except (TypeError, ValueError):
                return None
            return round(value * 1_000_000, 4) if value >= 0 else None

        return {
            "id": OPENROUTER_PREFIX + slug,
            "slug": slug,
            "label": (entry or {}).get("name") or slug,
            "provider": "openrouter",
            "available": openrouter_configured(),
            "known": entry is not None,
            "efforts": efforts,
            "default_effort": default_effort,
            # Without catalogue data, assume tools work; the API says so if not.
            "tools": entry is None or "tools" in (entry.get("supported_parameters") or []),
            "max_output_tokens": ((entry or {}).get("top_provider") or {}).get("max_completion_tokens"),
            "price_in_per_million": per_million("prompt"),
            "price_out_per_million": per_million("completion"),
        }

    def picker_models(self) -> List[dict]:
        catalogue = self.catalogue()
        return [self.model_info(slug, catalogue) for slug in self.favorite_slugs()]

    def all_models(self) -> List[dict]:
        """Every chat model in the catalogue (batch-only variants left out), by name."""
        catalogue = self.catalogue() or {}
        models = [
            self.model_info(slug, catalogue)
            for slug in catalogue
            if not slug.endswith(":batch")
        ]
        return sorted(models, key=lambda m: m["label"].lower())

    def knows(self, slug: str) -> bool:
        if slug in self.favorite_slugs():
            return True
        catalogue = self.catalogue()
        if catalogue is not None:
            return slug in catalogue
        return bool(_SLUG.match(slug))  # catalogue unavailable: let the API decide

    # ------------------------------------------------------------------
    # One turn
    # ------------------------------------------------------------------

    @staticmethod
    def _identity(label: str) -> str:
        vendor, sep, name = label.partition(": ")
        if sep and name:
            return f"You are {name}, an AI model made by {vendor}, reached through OpenRouter."
        return f"You are {label}, an AI model reached through OpenRouter."

    def stream_turn(
        self,
        question: str,
        history: Sequence[Tuple[str, str]] = (),
        model: str = "",
        effort: Optional[str] = None,
    ) -> Iterator[dict]:
        """Yield UI events while answering; the last event is {"type": "final", ...}."""
        slug = model.removeprefix(OPENROUTER_PREFIX)
        if not slug:
            raise CloudError("No OpenRouter model was chosen.")
        client = self._client()
        info = self.model_info(slug)
        enabled = self.tools.enabled(info["tools"])
        started_at = utc_now()
        started = time.perf_counter()

        request = {"model": slug, "stream": True}
        max_tokens = self.config.max_tokens
        if isinstance(info["max_output_tokens"], int) and info["max_output_tokens"] > 0:
            max_tokens = min(max_tokens, info["max_output_tokens"])
        request["max_tokens"] = max_tokens
        if info["efforts"]:
            if effort not in info["efforts"]:
                if effort:
                    yield {
                        "type": "notice",
                        "text": f"{info['label']} doesn't support effort '{effort}'; using '{info['default_effort']}'.",
                    }
                effort = info["default_effort"]
            if info["efforts"] == list(REASONING_SWITCH):
                request["reasoning"] = {"enabled": effort == "on"}
            else:
                request["reasoning"] = {"effort": effort}
        else:
            effort = None  # the model picks (or has no reasoning)
        if any(enabled.values()):
            request["tools"] = self.tools.openai_tools(enabled)

        messages: List[dict] = [{
            "role": "system",
            "content": fill_system_prompt(
                self._prompt_template, self._identity(info["label"]), self.tools.prompt(enabled)
            ),
        }]
        for user_text, assistant_text in history:
            if user_text.strip() and assistant_text.strip():
                messages.append({"role": "user", "content": user_text})
                messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": question})

        segments: List[str] = []
        thinking_seconds: List[float] = []
        timeline: List[str] = []
        tool_calls: List[dict] = []
        usage_totals: Dict[str, float] = {}
        served_by = slug
        finish_reason = None
        tool_counts: Dict[str, int] = {}
        request_count = 0

        while True:
            request_count += 1
            if request_count > self.tools.max_requests:
                raise CloudError(f"{info['label']} kept requesting tools; stopping this turn.")
            result = yield from self._stream_once(client, request, messages)
            served_by = result["model"] or served_by
            finish_reason = result["finish_reason"]
            self._add_usage(usage_totals, result["usage"])

            if result["reasoning"].strip():
                segments.append(f"<think>\n{result['reasoning'].strip()}\n</think>")
                thinking_seconds.append(result["thinking_seconds"])
                timeline.append("think")
            if result["content"]:
                segments.append(result["content"])

            calls = result["tool_calls"]
            if not calls:
                break
            requested = []
            for call in calls:
                try:
                    args = json.loads(call["arguments"] or "{}")
                except ValueError:
                    args = None  # reported back to the model as invalid input
                requested.append((call["name"], args))
            results, records = yield from self.tools.run_batch(
                requested, tool_counts, enabled, question, model
            )
            tool_calls.extend(records)
            timeline.extend("tool" for _ in records)

            assistant = {
                "role": "assistant",
                "content": result["content"] or None,
                "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                    for c in calls
                ],
            }
            if result["reasoning_details"]:
                assistant["reasoning_details"] = result["reasoning_details"]  # unchanged, in order
            elif result["reasoning"]:
                assistant["reasoning"] = result["reasoning"]
            messages.append(assistant)
            for call, outcome in zip(calls, results):
                content = outcome["content"]
                if outcome["is_error"]:
                    content = f"Error: {content}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})

        response_text = "\n\n".join(segment.strip() for segment in segments if segment.strip())
        if finish_reason == "length":
            response_text += "\n\n*(The answer was cut off at the output token limit.)*"
        elif finish_reason == "content_filter":
            response_text += "\n\n*(The provider's content filter stopped this answer.)*"
        if not response_text:
            response_text = "*(The model returned an empty answer.)*"

        metadata = {
            "timestamp_utc": started_at,
            "duration_seconds": round(time.perf_counter() - started, 6),
            "provider": "openrouter",
            "model_id": OPENROUTER_PREFIX + slug,
            "requested_model": slug,
            "model_name": info["label"],
            "served_by": served_by,
            "effort": effort,
            "stop_reason": finish_reason,
            "thinking_seconds": thinking_seconds,
            "timeline": timeline,
            "web_search_enabled": enabled["web_search"],
            "calculator_enabled": enabled["calculator"],
            "python_enabled": enabled["run_python"],
            "web_search_supported": info["tools"],
            "tool_used": bool(tool_calls),
            "tool_calls": tool_calls,
            "fallbacks": [],
            "refusal": None,
            "usage": usage_totals,
            "api_requests": request_count,
            "rag_used": False,
            "rag_matches": [],
        }
        yield {"type": "final", "response": response_text, "metadata": metadata}

    @staticmethod
    def _add_usage(totals: Dict[str, float], usage: Optional[dict]) -> None:
        if not isinstance(usage, dict):
            return
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        values = {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "cache_read_input_tokens": prompt_details.get("cached_tokens"),
            "reasoning_tokens": completion_details.get("reasoning_tokens"),
            "cost": usage.get("cost"),
        }
        for key, value in values.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value:
                totals[key] = totals.get(key, 0) + value
        if "cost" in totals:
            totals["cost"] = round(totals["cost"], 6)

    def _stream_once(self, client: httpx.Client, request: dict, messages: list):
        """Stream one request, yielding UI events. Returns the collected message parts."""
        reasoning: List[str] = []
        content: List[str] = []
        details: List[dict] = []
        calls: Dict[int, dict] = {}
        state = {"think_started": None, "thinking_seconds": 0.0, "plain_reasoning": False}
        finish_reason = None
        usage = None
        model = None

        def close_thinking():
            if state["think_started"] is not None:
                seconds = time.perf_counter() - state["think_started"]
                state["thinking_seconds"] += seconds
                state["think_started"] = None
                yield {"type": "thinking_end", "seconds": round(seconds, 1)}

        try:
            with client.stream("POST", "/chat/completions", json={**request, "messages": messages}) as response:
                if response.status_code != 200:
                    response.read()
                    raise self._http_error(response, request["model"])
                for line in response.iter_lines():
                    # ": OPENROUTER PROCESSING" keep-alives are SSE comments.
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise self._stream_error(chunk["error"], request["model"])
                    model = chunk.get("model") or model
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        pieces = delta.get("reasoning_details") or []
                        if pieces:
                            _merge_reasoning_details(details, pieces)
                        text = delta.get("reasoning")
                        if isinstance(text, str) and text:
                            state["plain_reasoning"] = True
                        elif not state["plain_reasoning"]:
                            text = _details_text(pieces)
                        else:
                            text = ""
                        if text:
                            if state["think_started"] is None:
                                state["think_started"] = time.perf_counter()
                                yield {"type": "thinking_start"}
                            reasoning.append(text)
                            yield {"type": "thinking", "text": text}
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            yield from close_thinking()
                            content.append(piece)
                            yield {"type": "text", "text": piece}
                        for tool_delta in delta.get("tool_calls") or []:
                            yield from close_thinking()
                            index = tool_delta.get("index")
                            if not isinstance(index, int):
                                index = len(calls)
                            entry = calls.setdefault(index, {"id": None, "name": "", "arguments": ""})
                            if tool_delta.get("id"):
                                entry["id"] = tool_delta["id"]
                            function = tool_delta.get("function") or {}
                            if function.get("name") and not entry["name"]:
                                entry["name"] = function["name"]
                            if isinstance(function.get("arguments"), str):
                                entry["arguments"] += function["arguments"]
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                yield from close_thinking()
        except httpx.TimeoutException as exc:
            raise CloudError(f"OpenRouter stopped responding ({request['model']}). Try again.") from exc
        except httpx.HTTPError as exc:
            raise CloudError("Could not reach OpenRouter. Check your internet connection.") from exc

        if finish_reason == "error":
            raise CloudError(f"{request['model']} failed while answering (OpenRouter reported an error).")
        tool_calls = []
        for position, index in enumerate(sorted(calls)):
            entry = calls[index]
            entry["id"] = entry["id"] or f"call_{position}"
            tool_calls.append(entry)
        return {
            "reasoning": "".join(reasoning),
            "reasoning_details": details,
            "content": "".join(content),
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": usage,
            "model": model,
            "thinking_seconds": round(state["thinking_seconds"], 1),
        }

    @staticmethod
    def _error_message(body: dict) -> str:
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            message = error.get("message") or ""
            raw = (error.get("metadata") or {}).get("raw")
            if isinstance(raw, str) and raw and raw not in message:
                message = f"{message} ({raw[:300]})"
            return message
        return ""

    def _http_error(self, response: httpx.Response, model: str) -> CloudError:
        try:
            message = self._error_message(response.json())
        except ValueError:
            message = response.text[:300]
        status = response.status_code
        if status == 401:
            return CloudError("OpenRouter rejected OPENROUTER_API_KEY. Check the key in .env.")
        if status == 402:
            return CloudError(f"OpenRouter: not enough credits for this request. Add credits on openrouter.ai. {message}".strip())
        if status == 403:
            return CloudError(f"OpenRouter blocked this request: {message or 'forbidden'}")
        if status == 404:
            return CloudError(f"OpenRouter doesn't offer the model {model}. {message}".strip())
        if status == 408:
            return CloudError(f"The request to {model} timed out. Try again.")
        if status == 429:
            retry_after = response.headers.get("retry-after")
            hint = f" Try again in {retry_after} s." if retry_after else ""
            return CloudError(f"Rate limited by OpenRouter ({model}).{hint}")
        if status == 502:
            return CloudError(f"{model} is down or returned an invalid response. Try again or pick another model.")
        if status == 503:
            return CloudError(f"No provider is available for {model} right now. Try again or pick another model.")
        return CloudError(f"OpenRouter error {status}: {message or response.reason_phrase}")

    @staticmethod
    def _stream_error(error, model: str) -> CloudError:
        if isinstance(error, dict):
            kind = (error.get("metadata") or {}).get("error_type")
            message = error.get("message") or "unknown error"
            return CloudError(f"{model} failed: {message}" + (f" ({kind})" if kind else ""))
        return CloudError(f"{model} failed: {error}")
