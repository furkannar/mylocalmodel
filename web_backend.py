"""FastAPI web chat: conversation storage, chat API, and streaming TTS.

Three kinds of model answer chat messages:
- Claude (cloud.py), the default. Needs ANTHROPIC_API_KEY in .env.
- OpenRouter models (openrouter.py): models from many vendors through one
  OPENROUTER_API_KEY. Model ids in this API are "openrouter:<OpenRouter id>".
- Local models: the Qwen engine (engine.py: Best-of-N selection, RAG, calculator)
  and GGUF models run by llama.cpp (llama_engine.py). Each loads on the first
  message sent to it, not at startup, and only one is kept in GPU memory at a time.
"""

import asyncio
import base64
import gc
import importlib.metadata
import json
import os
import re
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator, Optional

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
# Values already set in the environment win over .env.
load_dotenv(PROJECT_DIR / ".env")

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cloud import ClaudeProvider, CloudError, anthropic_configured
from common import strip_think_tags, utc_now
from config import GGUF_MODELS, LOCAL_MODEL_ID, OPENROUTER_PREFIX, ChatConfig, CloudConfig, OpenRouterConfig, TTSConfig
from openrouter import ALLOWED_EFFORTS as OPENROUTER_EFFORTS, OpenRouterProvider, openrouter_configured
from cloud_tools import CloudTools
from llama_engine import INSTALL_COMMAND, LlamaCppEngine, llama_cpp_installed
from web_search import WebSearch, tavily_configured
from tools.tts import VOICES as TTS_VOICES, get_tts, list_voices as tts_list_voices, warm_up as tts_warm_up

TTS_CONFIG = TTSConfig()
CLOUD_CONFIG = CloudConfig()
OPENROUTER_CONFIG = OpenRouterConfig()
LOCAL_CONFIG = ChatConfig()


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    # A Claude model id, "openrouter:<id>", "local", or a GGUF_MODELS id; defaults to default_model_id().
    model: Optional[str] = None
    effort: Optional[str] = None  # reasoning effort for cloud models; ignored by the local model


class ConversationStore:
    """Small local JSON store for conversations and turn metadata."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"version": 1, "conversations": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded.get("conversations"), dict):
                    self.data = loaded
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Warning: Could not load conversation history: {exc}")

    def _save(self):
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_path.replace(self.path)

    def create(self):
        now = utc_now()
        conversation = {
            "id": str(uuid.uuid4()),
            "title": "New chat",
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        with self.lock:
            self.data["conversations"][conversation["id"]] = conversation
            self._save()
        return conversation

    def get(self, conversation_id: str):
        with self.lock:
            conversation = self.data["conversations"].get(conversation_id)
            return json.loads(json.dumps(conversation)) if conversation else None

    def delete(self, conversation_id: str):
        with self.lock:
            if self.data["conversations"].pop(conversation_id, None) is None:
                return False
            self._save()
            return True

    def list(self):
        with self.lock:
            conversations = list(self.data["conversations"].values())
            return [
                {
                    "id": item["id"],
                    "title": item["title"],
                    "created_at": item["created_at"],
                    "updated_at": item["updated_at"],
                    "message_count": len(item["messages"]),
                }
                for item in sorted(
                    conversations, key=lambda item: item["updated_at"], reverse=True
                )
            ]

    def append_turn(self, conversation_id: str, user_text: str, assistant_text: str, metadata: dict):
        now = utc_now()
        with self.lock:
            conversation = self.data["conversations"].get(conversation_id)
            if conversation is None:
                return None
            if not conversation["messages"]:
                title = re.sub(r"\s+", " ", user_text).strip()
                conversation["title"] = title[:58] + ("…" if len(title) > 58 else "")
            conversation["messages"].extend([
                {
                    "id": str(uuid.uuid4()),
                    "role": "user",
                    "content": user_text,
                    "timestamp_utc": now,
                },
                {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": assistant_text,
                    "timestamp_utc": now,
                    "metadata": metadata,
                },
            ])
            conversation["updated_at"] = now
            self._save()
            return json.loads(json.dumps(conversation))


conversation_store = ConversationStore(PROJECT_DIR / "conversation_history.json")
# Tools shared by the cloud models: Tavily web search, the restricted calculator,
# and sandboxed Python verification scripts.
web_search = WebSearch(CLOUD_CONFIG.web_search_max_results, CLOUD_CONFIG.web_search_snippet_chars)
cloud_tools = CloudTools(CLOUD_CONFIG, web_search)
cloud_provider = ClaudeProvider(CLOUD_CONFIG, cloud_tools)
openrouter_provider = OpenRouterProvider(OPENROUTER_CONFIG, CLOUD_CONFIG, cloud_tools)

# The local engine is created on the first message sent to a local model (engine.py
# and torch are imported only then, too). One local model is loaded at a time so that
# they don't compete for VRAM; the lock covers a whole turn, so a model is never
# unloaded while it is answering.
_local_engine = None
_local_engine_id: Optional[str] = None
_local_engine_lock = threading.Lock()

# Bind to localhost by default so other machines on the network cannot read or
# delete conversations. Set LOCALQWEN_HOST=0.0.0.0 to expose it deliberately.
HOST = os.environ.get("LOCALQWEN_HOST", "127.0.0.1")
PORT = int(os.environ.get("LOCALQWEN_PORT", "8000"))


def local_model_label() -> str:
    name = LOCAL_CONFIG.local_model_path or LOCAL_CONFIG.model_name
    name = Path(name).name if LOCAL_CONFIG.local_model_path else name.split("/")[-1]
    return f"{name.removesuffix('-GGUF')} (local)"


def default_model_id() -> str:
    """Claude Sonnet 5.5, or the default OpenRouter model when only OpenRouter has a key."""
    if not anthropic_configured() and openrouter_configured() and OPENROUTER_CONFIG.default_model:
        return OPENROUTER_PREFIX + OPENROUTER_CONFIG.default_model
    return CLOUD_CONFIG.default_model


def _unload_local_engine() -> None:
    global _local_engine, _local_engine_id
    engine, _local_engine, _local_engine_id = _local_engine, None, None
    if engine is None:
        return
    if isinstance(engine, LlamaCppEngine):
        engine.close()
    del engine
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_local_engine(model_id: str):
    """Return the engine for model_id, replacing a different loaded local model.

    Call with _local_engine_lock held. A failed load is retried next time.
    """
    global _local_engine, _local_engine_id
    if _local_engine_id != model_id:
        _unload_local_engine()
        if model_id == LOCAL_MODEL_ID:
            from engine import ChatEngine  # imports torch/transformers only now
            _local_engine = ChatEngine(LOCAL_CONFIG)
        else:
            _local_engine = LlamaCppEngine(model_id, GGUF_MODELS[model_id])
        _local_engine_id = model_id
    return _local_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(
        f"Default model: {default_model_id()}. "
        f"Anthropic API key: {'set' if anthropic_configured() else 'NOT set (add it to .env)'}. "
        f"OpenRouter API key: {'set' if openrouter_configured() else 'not set'}. "
        f"Tavily web search: {'on' if tavily_configured() else 'off (no TAVILY_API_KEY)'}."
    )
    print("Local models are not loaded until you send them a message.")
    try:
        kokoro_version = importlib.metadata.version("kokoro-onnx")
        print(f"kokoro-onnx version: {kokoro_version}")
    except importlib.metadata.PackageNotFoundError:
        print("kokoro-onnx version: not installed")

    # TTS (download if missing + load) runs in the background. The server does
    # not wait for it: a /tts request that arrives first simply waits for the
    # same load to finish.
    tts_task = asyncio.create_task(asyncio.to_thread(tts_warm_up)) if TTS_CONFIG.enabled else None
    yield
    if tts_task is not None and not tts_task.done():
        tts_task.cancel()  # the worker thread finishes on its own; this only drops the handle
    print("Shutting down...")


app = FastAPI(title="Local Qwen Chat API", lifespan=lifespan)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
# No CORS middleware: the UI is served from this same origin, so cross-origin
# access is not needed and stays blocked by the browser.


@app.get("/conversations")
def list_conversations():
    return {"conversations": conversation_store.list()}


@app.post("/conversations")
def create_conversation():
    return conversation_store.create()


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation = conversation_store.get(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    if not conversation_store.delete(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True, "conversation_id": conversation_id}


@app.get("/models")
def list_models():
    """Models the UI can offer, each with its reasoning-effort options.

    OpenRouter models appear only when OPENROUTER_API_KEY is set; their effort
    levels and tool support come from OpenRouter's model catalogue.
    """
    claude_ready = anthropic_configured()
    models = [
        {
            "id": model_id,
            "label": label,
            "provider": "anthropic",
            "available": claude_ready,
            "efforts": list(CLOUD_CONFIG.effort_levels),
            "default_effort": CLOUD_CONFIG.default_effort,
            "tools": True,
        }
        for model_id, label in CLOUD_CONFIG.models.items()
    ]
    if openrouter_configured():
        models.extend(openrouter_provider.picker_models())
    models.append({
        "id": LOCAL_MODEL_ID,
        "label": local_model_label(),
        "provider": "local",
        "available": True,
        "loaded": _local_engine_id == LOCAL_MODEL_ID,
        "efforts": [],
        "default_effort": None,
        "tools": False,
    })
    gguf_ready = llama_cpp_installed()
    models.extend(
        {
            "id": model_id,
            "label": gguf.label,
            "provider": "local",
            "runtime": "llama.cpp",
            "available": gguf_ready,
            "unavailable_reason": None if gguf_ready else f"Needs llama-cpp-python: {INSTALL_COMMAND}",
            "loaded": _local_engine_id == model_id,
            "efforts": [],
            "default_effort": None,
            "tools": False,
        }
        for model_id, gguf in GGUF_MODELS.items()
    )
    return {
        "default_model": default_model_id(),
        "models": models,
        "anthropic_configured": claude_ready,
        "openrouter_configured": openrouter_configured(),
        "openrouter_catalogue_error": openrouter_provider.catalogue_error,
        "web_search": tavily_configured(),
        "calculator": CLOUD_CONFIG.enable_calculator,
        "python": CLOUD_CONFIG.enable_python,
    }


@app.get("/openrouter/models")
def list_openrouter_models():
    """Every model in OpenRouter's catalogue, for the "Other OpenRouter model" search."""
    if not openrouter_configured():
        raise HTTPException(status_code=400, detail="OPENROUTER_API_KEY is not set in .env")
    models = openrouter_provider.all_models()
    if not models and openrouter_provider.catalogue_error:
        raise HTTPException(status_code=502, detail=openrouter_provider.catalogue_error)
    return {"models": models}


def _history(conversation: dict) -> list:
    """(user, assistant) pairs with <think> blocks removed; both models get plain text."""
    history = []
    messages = conversation["messages"]
    for index in range(0, len(messages) - 1, 2):
        user_message, assistant_message = messages[index:index + 2]
        if user_message["role"] == "user" and assistant_message["role"] == "assistant":
            history.append((user_message["content"], strip_think_tags(assistant_message["content"])))
    return history


def _local_turn(question: str, history: list, model_id: str) -> Iterator[dict]:
    with _local_engine_lock:
        if _local_engine_id != model_id:
            yield {"type": "status", "text": "Loading the local model (first use downloads it; this can take a while)…"}
        engine = get_local_engine(model_id)
        if model_id != LOCAL_MODEL_ID:
            yield {"type": "status", "text": "Reading the prompt…"}
            yield from engine.stream_turn(question, history)
            return
        yield {"type": "status", "text": "Generating candidates and checking calculations…"}
        response, metadata = engine.respond(question, history)
        metadata.update({"provider": "local", "model_id": LOCAL_MODEL_ID})
        yield {"type": "final", "response": response, "metadata": metadata}


def _turn_events(request: ChatRequest, history: list) -> Iterator[dict]:
    model = request.model or default_model_id()
    if model == LOCAL_MODEL_ID or model in GGUF_MODELS:
        return _local_turn(request.message, history, model)
    if model.startswith(OPENROUTER_PREFIX):
        return openrouter_provider.stream_turn(request.message, history, model=model, effort=request.effort)
    return cloud_provider.stream_turn(request.message, history, model=model, effort=request.effort)


def _prepare(request: ChatRequest) -> dict:
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message is empty")
    model = request.model or default_model_id()
    if model.startswith(OPENROUTER_PREFIX):
        # A level the model doesn't support falls back to its default (with a notice).
        if request.effort and request.effort not in OPENROUTER_EFFORTS:
            raise HTTPException(status_code=400, detail=f"Unknown reasoning effort: {request.effort}")
        if not openrouter_provider.knows(model.removeprefix(OPENROUTER_PREFIX)):
            raise HTTPException(status_code=400, detail=f"Unknown OpenRouter model: {model}")
    elif model != LOCAL_MODEL_ID and model not in GGUF_MODELS:
        if model not in CLOUD_CONFIG.models:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
        if request.effort and request.effort not in CLOUD_CONFIG.effort_levels:
            raise HTTPException(status_code=400, detail=f"Unknown reasoning effort: {request.effort}")
    conversation = (
        conversation_store.get(request.conversation_id)
        if request.conversation_id else conversation_store.create()
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# Plain `def` endpoints (and sync generators) run in FastAPI's thread pool, so a
# long generation does not block the event loop (TTS streaming and /health keep
# working). ChatEngine.respond serialises GPU work with its own lock.
@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """Answer one message as Server-Sent Events.

    Events: conversation, status, thinking_start, thinking, thinking_end, text,
    tool_call, tool_result, fallback, notice, then done (or error).
    """
    conversation = _prepare(request)
    history = _history(conversation)

    def events():
        yield _sse("conversation", {"conversation_id": conversation["id"]})
        final = None
        try:
            for event in _turn_events(request, history):
                if event["type"] == "final":
                    final = event
                    break
                yield _sse(event["type"], event)
        except CloudError as exc:
            yield _sse("error", {"detail": str(exc)})
            return
        except Exception as exc:
            traceback.print_exc()
            yield _sse("error", {"detail": f"Generation failed: {exc}"})
            return
        if final is None:
            yield _sse("error", {"detail": "The model returned no answer."})
            return
        conversation_store.append_turn(conversation["id"], request.message, final["response"], final["metadata"])
        yield _sse("done", {
            "conversation_id": conversation["id"],
            "response": final["response"],
            "metadata": final["metadata"],
        })

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat")
def chat(request: ChatRequest):
    """Non-streaming variant: same turn, returned as one JSON object."""
    conversation = _prepare(request)
    history = _history(conversation)
    final = None
    try:
        for event in _turn_events(request, history):
            if event["type"] == "final":
                final = event
                break
    except CloudError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
    if final is None:
        raise HTTPException(status_code=500, detail="The model returned no answer.")

    conversation_store.append_turn(conversation["id"], request.message, final["response"], final["metadata"])
    return {
        "conversation_id": conversation["id"],
        "response": final["response"],
        "metadata": final["metadata"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "local_model_loaded": _local_engine is not None,
        "local_model_id": _local_engine_id,
        "anthropic_configured": anthropic_configured(),
        "openrouter_configured": openrouter_configured(),
        "web_search": tavily_configured(),
    }


@app.get("/tts/voices")
def tts_voices():
    """Return the available Kokoro TTS voice catalogue."""
    return {"voices": tts_list_voices()}


class TTSRequest(BaseModel):
    text: str
    voice: str = "af_heart"


def _tts_response(text: str, voice: str) -> StreamingResponse:
    """
    Stream synthesised speech as Server-Sent Events.

    Each SSE ``data:`` event carries a base64-encoded WAV blob for one sentence
    chunk (24 kHz, 16-bit PCM mono). A final ``event: done`` signals completion.
    """
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")
    if voice not in TTS_VOICES:
        raise HTTPException(status_code=400, detail=f"Unknown voice: {voice}")
    tts = get_tts()

    async def generate():
        try:
            async for samples, sample_rate in tts.synthesize_stream(text, voice=voice):
                wav_bytes = tts.chunk_to_wav_bytes(samples, sample_rate)
                b64 = base64.b64encode(wav_bytes).decode("ascii")
                yield f"data: {b64}\n\n"
        except Exception as exc:
            message = str(exc).replace("\n", " ")
            yield f"event: error\ndata: {message}\n\n"
        finally:
            yield "event: done\ndata: end\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/tts/stream")
async def tts_stream_post(request: TTSRequest):
    """Preferred TTS endpoint: text goes in the JSON body, so long answers are fine."""
    return _tts_response(request.text, request.voice)


@app.get("/tts/stream")
async def tts_stream_get(
    text: str = Query(..., description="Text to synthesise"),
    voice: str = Query("af_heart", description="Kokoro voice id"),
):
    """GET variant kept for short texts and manual testing (limited by URL length)."""
    return _tts_response(text, voice)


@app.get("/")
def root():
    return FileResponse(str(static_dir / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
