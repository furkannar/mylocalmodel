"""Local GGUF models run by llama.cpp (llama-cpp-python).

Transformers dequantizes GGUF weights to float16; llama.cpp keeps them packed, so a
Q4_K_M file uses roughly its file size in VRAM plus the KV cache. These models answer
with one streamed reply: Best-of-N, RAG and the calculator belong to engine.py only.
"""

from __future__ import annotations

import importlib.util
import time
from typing import Dict, Iterator, List, Sequence, Tuple

from common import utc_now
from config import GGUFModelConfig
from model_files import PendingDownload, _hub_cache_dir, _is_cached, _remote_size, report_pending_downloads

INSTALL_COMMAND = (
    "pip install llama-cpp-python==0.3.35 --only-binary llama-cpp-python "
    "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125"
)


def llama_cpp_installed() -> bool:
    return importlib.util.find_spec("llama_cpp") is not None


class ThinkSplitter:
    """Split streamed text into ("thinking" | "text", piece), even when a tag spans chunks."""

    def __init__(self):
        self.thinking = False
        self._buffer = ""

    def feed(self, chunk: str, final: bool = False) -> List[Tuple[str, str]]:
        self._buffer += chunk
        pieces = []
        while True:
            kind = "thinking" if self.thinking else "text"
            tag = "</think>" if self.thinking else "<think>"
            position = self._buffer.find(tag)
            if position < 0:
                break
            if position:
                pieces.append((kind, self._buffer[:position]))
            self._buffer = self._buffer[position + len(tag):]
            self.thinking = not self.thinking
        # Hold back an ending that could be the start of the next tag.
        held = 0
        if not final:
            held = next((n for n in range(len(tag) - 1, 0, -1) if self._buffer.endswith(tag[:n])), 0)
        ready = self._buffer[:len(self._buffer) - held]
        self._buffer = self._buffer[len(ready):]
        if ready:
            pieces.append((kind, ready))
        return pieces


class LlamaCppEngine:
    def __init__(self, model_id: str, config: GGUFModelConfig):
        if not llama_cpp_installed():
            raise RuntimeError(f"{config.label} needs llama-cpp-python. Install it with: {INSTALL_COMMAND}")
        # Importing torch loads the CUDA 12 runtime DLLs it ships with, which the
        # llama.cpp build needs; no separate CUDA toolkit has to be installed.
        import torch  # noqa: F401
        import llama_cpp
        from huggingface_hub import hf_hub_download

        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError(f"llama-cpp-python was installed without GPU support. Reinstall it with: {INSTALL_COMMAND}")

        self.model_id = model_id
        self.config = config
        if not _is_cached(config.repo_id, config.filename):
            report_pending_downloads([PendingDownload(
                f"LLM {config.repo_id}/{config.filename}",
                _remote_size(config.repo_id, config.filename),
                _hub_cache_dir(),
            )])
        path = hf_hub_download(config.repo_id, config.filename)
        print(f"[LLM] Loading {config.filename} with llama.cpp...")
        try:
            self.llm = llama_cpp.Llama(
                model_path=path,
                n_gpu_layers=-1,  # every layer on the GPU
                n_ctx=config.context_length,
                flash_attn=True,
                verbose=False,
            )
        except OSError as exc:
            if "0xc000001d" in str(exc).lower():  # illegal instruction
                raise RuntimeError(
                    f"llama-cpp-python {llama_cpp.__version__} was built for CPU instructions this "
                    f"processor lacks (usually AVX-512). Install the tested build with: {INSTALL_COMMAND}"
                ) from exc
            raise
        print("[LLM] Model loaded.")

    def close(self) -> None:
        self.llm.close()

    def _messages(self, question: str, history: Sequence[Sequence[str]]) -> List[Dict[str, str]]:
        """Build the chat, dropping the oldest turns that don't fit beside the answer."""
        def size(text: str) -> int:
            return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False)) + 8  # + role markers

        # 64 tokens cover the system line built into the chat template.
        budget = self.config.context_length - self.config.max_new_tokens - 64 - size(question)
        if budget < 0:
            raise ValueError(f"The message is too long for {self.config.label}'s context window.")
        kept = []
        for user_text, assistant_text in reversed(history):
            if not assistant_text.strip():
                continue
            budget -= size(user_text) + size(assistant_text)
            if budget < 0:
                break
            kept.append((user_text, assistant_text))
        messages = []
        for user_text, assistant_text in reversed(kept):
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": question})
        return messages

    def stream_turn(self, question: str, history: Sequence[Sequence[str]] = ()) -> Iterator[dict]:
        """Yield UI events while answering; the last event is {"type": "final", ...}."""
        config = self.config
        started_at = utc_now()
        started = time.perf_counter()
        stream = self.llm.create_chat_completion(
            messages=self._messages(question, history),
            stream=True,
            max_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            min_p=config.min_p,
            repeat_penalty=config.repeat_penalty,
            stop=list(config.stop),
        )

        splitter = ThinkSplitter()
        segments: List[List[str]] = []  # [kind, text] in the order produced
        thinking_seconds: List[float] = []
        think_started = None
        finish_reason = None
        chunks = 0

        def emit(pieces):
            nonlocal think_started
            for kind, text in pieces:
                if kind == "thinking" and think_started is None:
                    think_started = time.perf_counter()
                    yield {"type": "thinking_start"}
                elif kind == "text" and think_started is not None:
                    yield end_thinking()
                if segments and segments[-1][0] == kind:
                    segments[-1][1] += text
                else:
                    segments.append([kind, text])
                yield {"type": kind, "text": text}

        def end_thinking():
            nonlocal think_started
            seconds = round(time.perf_counter() - think_started, 1)
            thinking_seconds.append(seconds)
            think_started = None
            return {"type": "thinking_end", "seconds": seconds}

        for chunk in stream:
            choice = chunk["choices"][0]
            finish_reason = choice.get("finish_reason") or finish_reason
            content = choice["delta"].get("content")
            if content:
                chunks += 1
                yield from emit(splitter.feed(content))
        yield from emit(splitter.feed("", final=True))
        if think_started is not None:
            yield end_thinking()

        parts = [
            f"<think>\n{text.strip()}\n</think>" if kind == "thinking" else text.strip()
            for kind, text in segments
            if kind == "thinking" or text.strip()
        ]
        if finish_reason == "length":
            parts.append("*(The answer was cut off at the output token limit.)*")
        elif not any(kind == "text" and text.strip() for kind, text in segments):
            parts.append("*(The model returned an empty answer.)*")

        duration = time.perf_counter() - started
        yield {"type": "final", "response": "\n\n".join(parts), "metadata": {
            "timestamp_utc": started_at,
            "duration_seconds": round(duration, 6),
            "provider": "local",
            "runtime": "llama.cpp",
            "model_id": self.model_id,
            "model_name": config.label,
            "gguf_file": config.filename,
            "max_length": config.context_length,
            "max_new_tokens": config.max_new_tokens,
            "generated_tokens": chunks,  # llama.cpp streams about one token per chunk
            "stop_reason": finish_reason,
            "thinking_seconds": thinking_seconds,
            "timeline": ["think"] * len(thinking_seconds),
            "tool_used": False,
            "tool_calls": [],
            "rag_used": False,
            "rag_matches": [],
            "generation": {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "min_p": config.min_p,
                "repetition_penalty": config.repeat_penalty,
            },
        }}
