from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parent

# Model id used by the web app for the local Qwen engine (as opposed to a Claude model id).
LOCAL_MODEL_ID = "local"
# Web-app model ids for OpenRouter models are this prefix + the OpenRouter id,
# e.g. "openrouter:openai/gpt-6.2-sol".
OPENROUTER_PREFIX = "openrouter:"


@dataclass
class CloudConfig:
    """Configuration for cloud (Claude) models. API keys come from .env, never from here."""

    default_model: str = "claude-sonnet-5-5"
    # Model id -> label shown in the model picker.
    models: Dict[str, str] = field(default_factory=lambda: {
        "claude-sonnet-5-5": "Claude Sonnet 5.5",
        "claude-opus-5-5": "Claude Opus 5.5",
    })
    effort_levels: Tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
    # Sent explicitly on every request: the API default differs per model
    # (Sonnet 5.5 defaults to high, Opus 5.5 to medium).
    default_effort: str = "high"
    max_tokens: int = 64000  # requests are streamed, so a large output cap is safe
    # Server-side refusal fallback: if a safety classifier declines, the API
    # re-runs the request on a fallback model it picks per refusal category.
    use_refusal_fallback: bool = True
    # Web search (Tavily) tool, offered only when TAVILY_API_KEY is set.
    web_search_max_results: int = 5
    web_search_max_rounds: int = 5  # search requests allowed per answer
    web_search_snippet_chars: int = 2_000  # per result passed to the model
    # Calculator tool (the local model's restricted calculator, tools/calculator.py).
    enable_calculator: bool = True
    calculator_max_calls: int = 10  # calculator calls allowed per answer
    calculator_timeout_seconds: float = 5.0  # compute time per expression
    # run_python tool: short verification scripts in a locked-down process
    # (tools/python_sandbox.py). Windows checks the CPU limit periodically, so a
    # runaway script can overrun it by a few seconds; the wall-clock limit is exact.
    enable_python: bool = True
    python_max_runs: int = 6  # scripts allowed per answer
    python_cpu_seconds: float = 10.0
    python_wall_seconds: float = 20.0
    python_memory_mb: int = 512
    python_max_output_chars: int = 8_000
    python_max_code_chars: int = 6_000
    # System prompt shared by Claude and OpenRouter models ({identity} names the
    # model, {tools} describes the tools it has).
    system_prompt_path: Path = field(
        default_factory=lambda: PROJECT_DIR / "prompts" / "system_prompt.md"
    )


@dataclass
class OpenRouterConfig:
    """OpenRouter: one API key (OPENROUTER_API_KEY in .env) for models from many vendors.

    Tool settings (web search, calculator) and the system prompt come from CloudConfig.
    """

    base_url: str = "https://openrouter.ai/api/v1"
    # Listed first in the OpenRouter group, and the app's default model when
    # OPENROUTER_API_KEY is set but ANTHROPIC_API_KEY is not.
    default_model: str = "nvidia/nemotron-3.5-super-vl:free"
    # Models listed in the picker (OpenRouter ids). OPENROUTER_MODELS in .env
    # (comma-separated) replaces this list; default_model is always included.
    # Any other model from OpenRouter's catalogue can be added from the UI with
    # "Other OpenRouter model…".
    models: Tuple[str, ...] = (
        "nvidia/nemotron-3.5-super-vl:free",
        "openai/gpt-6.2-sol",
        "google/gemini-3.8-flash",
        "x-ai/grok-4.7",
        "moonshotai/kimi-k3.1-pro",
        "deepseek/deepseek-v4.1-flash",
    )
    # Output cap per request; lowered to the model's own limit when the catalogue gives one.
    max_tokens: int = 32_000
    catalogue_ttl_seconds: int = 3_600  # how long the fetched model catalogue is reused
    read_timeout_seconds: float = 300.0  # longest silence allowed while a response streams
    app_title: str = "Local Qwen Chat"  # sent as X-OpenRouter-Title (app attribution)


@dataclass
class GGUFModelConfig:
    """A local GGUF model run by llama.cpp (llama_engine.py), web app only."""

    label: str
    repo_id: str
    filename: str
    # Prompt + answer. For Phi-4-mini the KV cache takes about 2 GB of VRAM at 16K.
    context_length: int = 16_384
    max_new_tokens: int = 8_192  # includes the model's thinking
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 0  # 0 disables
    min_p: float = 0.0
    repeat_penalty: float = 1.0  # 1.0 disables; penalties hurt long reasoning
    stop: Tuple[str, ...] = ()


# Extra entries in the "Local GPU" group of the model picker: model id -> settings.
GGUF_MODELS: Dict[str, GGUFModelConfig] = {
    "local:phi-4-mini-reasoning": GGUFModelConfig(
        label="Phi-4-mini-reasoning Q4_K_M (local)",
        repo_id="unsloth/Phi-4-mini-reasoning-GGUF",
        filename="Phi-4-mini-reasoning-Q4_K_M.gguf",
        stop=("<|end|>",),
    ),
}


@dataclass
class TTSConfig:
    """Configuration for the Kokoro TTS tool."""

    enabled: bool = True
    default_voice: str = "af_heart"
    speed: float = 1.0


@dataclass
class RAGConfig:
    """Configuration for the RAG retriever tool (single source of truth for RAG settings)."""

    max_cosine_distance: float = 0.75  # Only inject matches with D_cos <= this value
    top_k: int = 3  # Maximum number of reference QA pairs injected into the prompt
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dataset_name: str = "FreedomIntelligence/RAG-Instruct"
    dataset_config: Optional[str] = None  # the dataset has only the default config
    dataset_split: str = "train"  # the only split (~40.5K rows)
    # Rows to index (the split has 40,541). Indexing every long answer is slow for
    # MiniLM, so only the first 12K are used. They are streamed from the Hub's
    # Parquet export; only the needed row groups are fetched and nothing is stored.
    max_rows: int = 12_000
    max_context_chars: int = 1_200  # Per retrieved answer injected into the prompt; RAG-Instruct answers are long
    cache_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "tools" / "rag_cache"
    )


@dataclass
class ChatConfig:
    """Configuration shared by the CLI and the web chat."""

    # Pre-quantized to 4-bit NF4 (~1.1 GB download); the weights stay 4-bit in VRAM.
    model_name: str = "unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit"
    # bitsandbytes quantization applied while loading: "4bit", "8bit" or "none" (float16).
    # A checkpoint that is already quantized, like the default, keeps its own settings.
    quantization: str = "4bit"
    # Optional GGUF file in the model_name repository. Transformers dequantizes GGUF
    # weights to float16, so this saves no VRAM and requires quantization = "none".
    gguf_file: str = ""
    local_model_path: str = r""  # If set, uses local model path instead of downloading from HF
    attention_implementation: str = "sdpa"  # PyTorch fused attention when supported by CUDA hardware
    system_prompt: str = (
        "You are a careful assistant. Answer the user's actual request directly and stay "
        "on topic. Do not introduce unrelated calculations. Use inline LaTeX for any "
        "equations you include. When you provide code, format it as a fenced Markdown "
        "code block and include a language label when appropriate."
    )
    calculator_prompt: str = (
        "You have a calculator tool. Decide for yourself whether it is needed: use it only "
        "when answering requires computing a numeric result. Do not use it for questions "
        "that merely mention numbers, years, versions, or names such as GPT-3, COVID-19, "
        "or Windows 11. To use it, reply with only <calculator>expression</calculator> and "
        "wait for the result. The expression must be pure math: +, -, *, /, //, %, "
        "parentheses, ** or ^; constants pi, e, tau; functions sqrt, log, pow, max, min, "
        "abs, sin, cos, tan, exp, ceil, floor, round, sum, prod, mean; calculus functions "
        "diff, integrate, limit, approx. Trigonometric functions use radians. Variables are "
        "only allowed inside calculus functions. No prose, assignments, or Python code. "
        "Treat the returned result as authoritative and answer concisely with units."
    )
    enable_calculator: bool = True
    calculator_timeout_seconds: float = 2.0  # Compute time allowed per calculator expression
    max_calculator_rounds: int = 2  # Calculator calls allowed per response (includes repairs)
    max_length: int = 8192
    max_new_tokens: int = 2048
    temperature: float = 0.7  # Generation temperature for sampling
    calibration_temperature: float = 1.143  # Temperature for confidence calibration (T_gen * T_calib = 0.8)
    do_sample: bool = True
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 0  # 0 disables; values like 3 break code and math, which repeat n-grams
    best_of_n: int = 4  # Number of candidate responses to sample and score per turn
    show_candidate_scores: bool = True  # Display candidate scores and ranking in CLI output
    enable_rag: bool = True  # Automatically retrieve relevant Wikipedia QA context
    rag: RAGConfig = field(default_factory=RAGConfig)
    # Fallback stop strings, matched only at the start of a line. Qwen normally ends
    # with its <|im_end|> EOS token; these catch a model that starts a fake new turn.
    stop_sequences: List[str] = field(default_factory=lambda: [
        "User:",
        "Human:",
        "Assistant:",
        "Instruction:",
        "### Instruction:",
        "### Response:",
    ])
