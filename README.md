# mylocalmodel

A CUDA-based chat application for Qwen instruct models, with both a command-line interface and a browser-based chat interface. Each turn samples multiple responses, ranks them by temperature-scaled, length-normalized token log-likelihood, and returns the highest-scoring response.

The web chat can also answer with Claude cloud models (Claude Sonnet 5.5 by default, or Claude Opus 5.5) with selectable reasoning effort, collapsible thinking, and optional Tavily web search, and with hundreds of other models (GPT, Gemini, Grok, DeepSeek, and more) through [OpenRouter](#openrouter-models). The local model is loaded only when you send it a message. See [Cloud models (Claude)](#cloud-models-claude).

## Features

- Uses the Qwen chat template for system prompts and multi-turn conversation history.
- Generates a configurable Best-of-N batch of candidate responses.
- Scores candidates using the mean log-probability of generated tokens after temperature scaling. The geometric mean token probability is also shown as a percentage.
- Optionally prints scores for all candidates and marks the selected response.
- Can load a model from Hugging Face or from a local model directory.
- Drops the oldest conversation turns when the prompt exceeds the configured context budget.
- Includes a restricted calculator tool for arithmetic, numeric functions, and selected symbolic-calculus operations. **The model decides when to use it**; no keyword detector forces a tool call.
- **Persistent calculator worker process**, started once with the app and reused for every call, with a hard 2-second compute timeout per expression. A hung calculation kills and replaces the worker.
- **AST-based expression validation** with depth, node count, size, and exponent limits to mitigate unsafe or pathological inputs.
- **Repetition penalty** and optional n-gram blocking (`no_repeat_ngram_size`, off by default because it breaks code and math).
- **Separate generation and calibration temperatures** for independent control of sampling diversity and ranking confidence.
- **Memory-light candidate scoring**: per-token log-probabilities are recorded during generation instead of keeping the full `[N, steps, vocabulary]` score tensor on the GPU.
- **Parallel startup**: the LLM, the RAG retriever, and (in the web app) the TTS model download and load at the same time. Missing files are reported with their sizes before downloading, with a warning if the disk looks too full.
- One shared chat engine (`engine.py`) used by both the CLI and the web app, so both behave the same.
- Provides a browser chat with persistent conversation history, per-turn generation and tool metadata, and controls to reopen or delete conversations.
- Renders assistant Markdown, fenced code blocks, and inline or display LaTeX in the browser chat. Common unwrapped commands such as `\frac{1}{2}` are automatically given inline math delimiters; generated HTML is sanitized before display.
- **Automated RAG knowledge grounding**: Retrieves Wikipedia-grounded question-answer context from the first 12,000 rows of [`FreedomIntelligence/RAG-Instruct`](https://huggingface.co/datasets/FreedomIntelligence/RAG-Instruct), streamed (never fully downloaded), using `sentence-transformers/all-MiniLM-L6-v2` dense embeddings and cosine distance filtering ($D_{\cos} \le 0.75$), with the embedding index cached in `tools/rag_cache/`.
- Renders collapsible RAG reference cards in the browser chat showing retrieved Wikipedia QA pairs, question, answer, cosine distance, and similarity score.
- **Text-to-Speech (TTS)** integration using Kokoro ONNX for streaming audio playback in the web interface.
- Keeps conversation contents, calculator audit logs, and RAG cache indices in local files excluded from Git.
- **Cloud models in the web chat**: Claude Sonnet 5.5 (default) or Claude Opus 5.5, picked per message, with a reasoning-effort selector (`low` to `max`). Answers stream live; Claude's thinking is shown in collapsible `<think>` blocks.
- **OpenRouter models**, when `OPENROUTER_API_KEY` is set: a short list in the picker, plus a search over OpenRouter's whole catalogue. Each model's own reasoning-effort levels are offered.
- **Web search for cloud models** through Tavily, when `TAVILY_API_KEY` is set. Each search appears as a card with its result links.
- **Calculator for cloud models**: Claude and OpenRouter models that support tools can call the same restricted calculator as the local model, to compute or check numbers, derivatives, integrals, and limits.
- **Python checks for cloud models** (ReAct-style): the model can run short verification scripts with numpy, sympy, scipy, and mpmath in a locked-down process, read the output, and continue. Scripts are limited to light work: no files, network, or child processes, and capped memory, CPU, and run time.
- **Lazy local model**: the web app starts without loading torch or the Qwen model; they load on the first message sent to the local model.
- API keys are read from a `.env` file that Git ignores (`.env.example` shows the format).

## Examples

### Calculator example

For a jacket that costs $80, has a 25% discount, and then 8% sales tax, the calculation is:

```text
<calculator>80 * (1 - 25 / 100) * (1 + 8 / 100)</calculator>
Calculator result: 64.8
```

The final price is **$64.80**. This is the calculator format used in the system's few-shot example.

## Requirements

- Python 3.9 or newer.
- A CUDA-enabled NVIDIA GPU and a PyTorch build with CUDA support. The application exits with an error if CUDA is unavailable.
- Enough GPU memory for the selected model and the batched candidates.

> [!IMPORTANT]
> The default model is stored in 4-bit NF4 and stays 4-bit in GPU memory through `bitsandbytes`. The KV cache for the batched candidates needs additional memory. Setting `gguf_file` loads a GGUF file instead, but Transformers dequantizes GGUF weights to float16, so that saves no VRAM and requires `quantization = "none"`. This is not llama.cpp inference.

Python dependencies are listed in `requirements.txt`:

- `torch`
- `transformers` (4.56 or newer)
- `sentencepiece`
- `tiktoken`
- `sympy` (symbolic calculator operations)
- `bitsandbytes` and `accelerate` (4-bit/8-bit quantized model loading)
- `gguf` (optional: loading GGUF weights through Transformers)
- `llama-cpp-python` (local GGUF models in the web app; prebuilt CUDA 12 wheel)
- `fastapi` and `uvicorn` (web interface)
- `datasets` (streaming the RAG dataset from the Hugging Face Hub)
- `sentence-transformers` (dense vector embeddings for semantic retrieval)
- `tqdm` (progress tracking for embedding calculation)
- `kokoro-onnx>=0.6.0` (text-to-speech; version 0.6.0+ required for speed parameter fix)
- `soundfile` (audio file handling)

Install a CUDA-compatible PyTorch build as described in the setup steps below.

## Setup and run

Clone the repository and enter its directory:

```bash
git clone https://github.com/TheOfficialFurkanNar/mylocalmodel.git
cd mylocalmodel
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Activate the environment, install the CUDA-compatible PyTorch build using the command from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the remaining project requirements. The web interface dependencies are included in `requirements.txt`.

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Start the command-line chat:

```bash
python run.py
```

The default model is `unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit`, a 4-bit version of `Qwen/Qwen2.5-Coder-1.5B-Instruct`. Transformers downloads the model from Hugging Face on the first run unless `local_model_path` is set in `config.py` to a local Transformers model directory. Type `quit` or `exit` to end the session.

To use the web chat with the conversation sidebar, put your API keys in `.env` (see [Cloud models (Claude)](#cloud-models-claude); the local model needs no key), start the API and UI with `python web_backend.py`, then open `http://127.0.0.1:8000` in your browser. Pick the model in the header: Claude Sonnet 5.5 is the default (or Nemotron 3.5 Super VL through OpenRouter if only `OPENROUTER_API_KEY` is set). The server listens on `127.0.0.1` only, so other machines on your network cannot read or delete your conversations. To expose it deliberately, set `LOCALQWEN_HOST=0.0.0.0` (and optionally `LOCALQWEN_PORT`) before starting it.

### First run and downloads

At startup the app checks which files are already on disk and prints what is missing, for example:

```text
Downloading 3 missing item(s) in parallel:
  - LLM unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit (~1.06 GB)
  - Embedding model sentence-transformers/all-MiniLM-L6-v2 (~0.10 GB)
  - RAG dataset FreedomIntelligence/RAG-Instruct, first 12000 rows (to build the index) (streamed, not stored on disk)
```

The LLM and the RAG retriever then download and load concurrently. The CLI does this at startup; the web app does it on the first message sent to the local model (the Kokoro TTS files download in the background at server startup). If a drive has less free space than the downloads need (plus 10%), a warning suggests freeing space or pointing `HF_HOME` at another drive. Files that are already present are never downloaded again. Hugging Face models go to the Hugging Face cache (`HF_HOME`, by default `~/.cache/huggingface`), TTS files to `tools/tts_cache/`, and the RAG index to `tools/rag_cache/`.

## Configuration

Edit the defaults in `config.py` (`ChatConfig`) before launching. Common settings include:

| Setting | Default                                   | Purpose |
| --- |-------------------------------------------| --- |
| `model_name` | `unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit` | Hugging Face model repository |
| `quantization` | `4bit` | `4bit`, `8bit` or `none` (float16), applied while loading; an already quantized checkpoint keeps its own settings |
| `gguf_file` | empty | Optional GGUF file in the repository; dequantized to float16, so it requires `quantization = "none"` |
| `local_model_path` | empty                                     | Local Transformers model directory; takes precedence over the Hub model and GGUF file |
| `attention_implementation` | `sdpa`                                    | PyTorch scaled dot product attention; uses a fused CUDA attention kernel when supported |
| `best_of_n` | `4`                                       | Number of candidates generated in one batch |
| `max_length` | `8192`                                    | Prompt context budget, including generation allowance |
| `max_new_tokens` | `2048`                                    | Maximum tokens generated per candidate |
| `temperature` | `0.7`                                     | Sampling temperature used during generation |
| `calibration_temperature` | `1.143`                                   | Temperature for scoring (T_gen × T_calib = 0.8 effective) |
| `top_k` / `top_p` | `40` / `0.9`                              | Sampling filters |
| `repetition_penalty` | `1.15`                                    | Penalty factor to reduce repetitive token generation |
| `no_repeat_ngram_size` | `0`                                       | Blocks repeated n-grams when > 0. Off by default: code and math legitimately repeat short token sequences |
| `show_candidate_scores` | `True`                                    | Whether to print candidate scores and token counts |
| `system_prompt` | concise general instructions              | Keeps answers on topic, uses inline LaTeX for equations, and asks for fenced code blocks |
| `enable_calculator` | `True`                                    | Offers the calculator tool to the model on every turn |
| `calculator_prompt` | calculator syntax and usage instructions  | Explains when (and when not) to use the calculator and its syntax |
| `calculator_timeout_seconds` | `2.0`                                     | Compute time allowed per calculator expression (worker startup is not counted) |
| `max_calculator_rounds` | `2`                                       | Calculator calls allowed per response, including repair attempts |
| `enable_rag` | `True`                                    | Whether to automatically retrieve Wikipedia reference QA pairs before generation |
| `rag` | `RAGConfig()`                             | RAG settings, see below |
| `stop_sequences` | `User:`, `Assistant:`, …                  | Fallback stop strings, only matched at the start of a line |

`RAGConfig` holds all retrieval settings:

| Setting | Default | Purpose |
| --- | --- | --- |
| `dataset_name` | `FreedomIntelligence/RAG-Instruct` | Hugging Face dataset with `question` and `answer` columns |
| `dataset_split` | `train` | Split to stream (RAG-Instruct only has `train`, 40,541 rows) |
| `max_rows` | `12000` | Number of rows streamed and indexed; startup raises `RuntimeError` if a different number of rows is loaded |
| `embedding_model_name` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for the index and queries |
| `max_cosine_distance` | `0.75` | Only matches with $D_{\cos} \le$ this value are injected |
| `top_k` | `3` | Maximum number of matches injected into the prompt |
| `max_context_chars` | `1200` | Each injected answer is cut to this length (RAG-Instruct answers are long) |
| `cache_dir` | `tools/rag_cache` | Where the embedding index is cached |

Lower `best_of_n` or `max_new_tokens` to reduce GPU memory use and generation time. Increasing `best_of_n` samples more candidates, but does not guarantee a better answer; selection relies on the model's own token likelihoods. The `sdpa` attention setting uses PyTorch's scaled dot product attention, which can dispatch to its fused Flash Attention CUDA kernel when the GPU, dtype, and installed PyTorch build support it; otherwise PyTorch selects another supported SDPA kernel. This is distinct from Dao-AILab's standalone FlashAttention-2 package, whose maintainers describe Windows support as experimental.

## Cloud models (Claude)

The web chat can send a message to Claude instead of the local model. Choose the model in the header for each message:

| Model | Id | Notes |
| --- | --- | --- |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | Default. Fast and capable. |
| Claude Opus 5.5 | `claude-opus-5-5` | Most capable in the picker; costs about twice as much per token. |
| Local Qwen | `local` | Loaded on its first message (GPU). This choice is not restored after a page reload, so the model only loads when you pick it. |
| Phi-4-mini-reasoning Q4_K_M | `local:phi-4-mini-reasoning` | Local GGUF model; see [Local GGUF models](#local-gguf-models-llamacpp). |

### Local GGUF models (llama.cpp)

GGUF models in the web app's **Local GPU** group run through `llama-cpp-python`, which keeps the weights quantized in VRAM. Phi-4-mini-reasoning (`unsloth/Phi-4-mini-reasoning-GGUF`, 2.49 GB download) is included. `requirements.txt` installs the prebuilt CUDA wheel (about 0.6 GB). To install only that package:

```bash
pip install llama-cpp-python==0.3.35 --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125
```

Keep the pinned version unless you have checked a newer one: some published wheels need AVX-512, which most Intel Core CPUs lack, and crash with Windows error `0xc000001d`.

It uses the CUDA 12 libraries bundled with PyTorch, so it needs a `cu12x` PyTorch build. The model downloads and loads on its first message. Only one local model stays in GPU memory: sending a message to another one unloads it. These models stream their thinking and answer, and do not use Best-of-N, RAG, or the calculator. Add models or change the context length and sampling in `GGUF_MODELS` in `config.py`. The CLI (`run.py`) uses the Qwen model only.

### API keys (`.env`)

Copy `.env.example` to `.env` and fill in:

```dotenv
ANTHROPIC_API_KEY=   # required for Claude
TAVILY_API_KEY=      # optional: enables web search for Claude and OpenRouter models
OPENROUTER_API_KEY=  # optional: enables OpenRouter models
OPENROUTER_MODELS=   # optional: comma-separated OpenRouter ids for the picker
```

`.env` is listed in `.gitignore`. Variables already set in your shell take precedence over `.env`. Restart the server after editing it.

### Reasoning effort and thinking

The **Effort** picker sets `output_config.effort` (`low`, `medium`, `high`, `xhigh`, `max`; default `high`). Higher effort thinks longer, gives better answers on hard problems, and uses more tokens. Claude uses adaptive thinking: it decides how much to think within that effort. Its reasoning summaries stream into a "Thinking…" block that collapses to "Thought for N s" when it ends. They are saved in the conversation as `<think>…</think>` segments before the answer, and the UI renders every such segment as a collapsible block. Thinking is removed from the history sent back to any model on later turns, so a conversation can switch between Claude, OpenRouter models, and the local model.

### System prompt

The cloud models' instructions are in `prompts/system_prompt.md` (shared by Claude and OpenRouter models): how to calibrate depth, handle ambiguity, be candid about uncertainty, write code and math, and format for this UI (Markdown, KaTeX, read-aloud TTS). `{identity}` (which model it is), `{tools}` (the tools it has and how to use them), and `{date}` are filled in per request. Edit the file and restart to change them. Cloud settings (models, default effort, output limit, and the search, calculator, and Python limits) are in `CloudConfig` in `config.py`.

### Web search (Tavily)

With `TAVILY_API_KEY` set, Claude (and every OpenRouter model that supports tools) gets a `web_search` tool. Web search is for cloud models only: the local model never gets it. The model decides when to search; the server runs the Tavily query and returns titles, URLs, dates, and page extracts. The model is told to cite the sources it uses. Up to `web_search_max_rounds` (default 5) searches run per answer, in parallel when the model requests several at once.

### Calculator

Cloud models also get a `calculator` tool: the same restricted calculator the local model uses (see [Calculator tool](#calculator-tool) and [Calculator safeguards](#calculator-safeguards)), with the same whitelist and a separate worker process. The model decides when to use it, for example to check a numeric result or a derivative, integral, or limit instead of working it out by hand. Each call appears as a 🧮 card with the expression and result, and is logged to `calculator_calls.jsonl` with the model id. Limits per answer: `calculator_max_calls` (default 10) calls and `calculator_timeout_seconds` (default 5) of compute per expression. Set `enable_calculator = False` in `CloudConfig` to turn it off. OpenRouter models without tool support get neither tool. The calculator has no infinity symbol, so improper integrals and limits at infinity are not supported.

### Python checks (`run_python`)

Cloud models that support tools also get `run_python`, for short scripts that verify a claim: a numeric result, a symbolic identity or integral (SymPy, including `sympy.oo`), eigenvalues, a quick numerical integral or ODE solve, a units sanity check. The model is told to work ReAct-style: think about what would confirm or refute a claim, run a small check, read the output, and continue or fix its reasoning. Each run appears as a 🐍 card with its purpose, code, output, and the CPU time and memory it used, and is logged to `python_runs.jsonl` (ignored by Git).

The tool is for light checks, not pipelines, and that is enforced, not just requested (`tools/python_sandbox.py`):

- **Static checks** before running: at most 6,000 characters; imports only from a small allowlist (math, fractions, decimal, statistics, itertools, collections, numpy, sympy, scipy, mpmath, and a few other small standard modules); no `open`, `exec`, `eval`, `__import__`, `getattr`, or dunder-attribute access.
- **Runtime guards** in the child process: an audit hook, installed after the allowed libraries load, blocks writing files, reading files outside the Python installation (so `.env` and your files are out of reach), listing folders, network access, starting processes, and `ctypes`.
- **Operating-system limits**: on Windows, a Job Object caps memory (512 MB) and CPU time (about 10 s; Windows enforces this periodically, so a runaway loop can overrun by a few seconds), allows no child processes, and kills the process when the run ends. On Linux and macOS, resource limits do the same. A 20 s wall-clock limit and an 8,000-character output cap apply everywhere.
- **Isolation**: every run is a fresh process (`python -I`) with no API keys in its environment and an empty temporary working directory that is deleted afterwards. Scripts run one at a time, and at most `python_max_runs` (default 6) per answer.

These layers make the tool safe for its purpose, but they are not a full virtual-machine sandbox. Set `enable_python = False` in `CloudConfig` to turn it off.

### Refusals

Requests opt into the API's server-side refusal fallback (`fallbacks: "default"`): if a safety classifier declines a request, the API retries it on a fallback model, and the UI notes the switch. If every model declines, the app says that Claude declined instead of showing a partial answer.

### OpenRouter models

[OpenRouter](https://openrouter.ai) gives one API key for models from many vendors. With `OPENROUTER_API_KEY` set, the picker gets a **Cloud · OpenRouter** group:

- **The default OpenRouter model** is NVIDIA Nemotron 3.5 Super VL (free), `nvidia/nemotron-3.5-super-vl:free` (`OpenRouterConfig.default_model`). It is always listed first, and it becomes the app's default model when `OPENROUTER_API_KEY` is set but `ANTHROPIC_API_KEY` is not. Free models on OpenRouter have tighter rate limits than paid ones.
- **The other listed models** come from `OpenRouterConfig.models` in `config.py`, or from `OPENROUTER_MODELS` in `.env` if you set it (comma-separated OpenRouter ids such as `openai/gpt-6.2-sol,google/gemini-3.8-flash`). The defaults were picked from OpenRouter's catalogue in November 2026; models come and go, so edit the list to taste.
- **Other OpenRouter model…** opens a search over OpenRouter's whole catalogue with prices per million tokens. A model you add is remembered in this browser; the ✕ button next to the picker removes it.
- **Reasoning effort**: the Effort picker shows only the levels the selected model supports (from OpenRouter's catalogue, for example `low` to `high`, or `none` to turn reasoning off) and defaults to the model's own default. Models whose reasoning is optional but has no effort levels (such as Nemotron) get a **Thinking** on/off switch instead, on by default. Models without reasoning control hide the picker.
- **Thinking**: reasoning text that the model returns streams into the same collapsible block as Claude's. Some models reason without returning the text; then there is no block.
- **Web search** works for models whose catalogue entry supports tools.
- **Cost**: each turn's details card shows the tokens and the cost OpenRouter reported for it.

Requests go to OpenRouter's Chat Completions API (`openrouter.py`, plain `httpx`). OpenRouter decides which upstream provider serves the model; the details card shows the model id it reports.

## Calculator tool

The calculator is offered to the model on every turn, and **the model decides whether to use it**. Earlier versions used a keyword detector that forced a calculator call whenever a message contained a digit and a symbol such as `-`, so questions like "What is GPT-3?" or "How does COVID-19 spread?" were wrongly treated as math. That detector and the forced retry are gone.

When the selected response contains `<calculator>expression</calculator>`, the app evaluates the expression and adds the exchange to the prompt as real conversation turns: the model's tool call as an assistant message, then the result (or error) as a user message. The model then writes its answer. RAG context stays in the prompt during this step. The tag must contain one math expression only; assignments, `print` calls, and other Python statements are rejected. Names that are not math, such as `GPT` in `GPT-3`, are rejected too: variables are only allowed inside `diff`, `integrate`, and `limit`.

If evaluation fails, the model sees the error and can either retry with a valid expression or answer directly if no calculation is actually needed. Calculator requests are limited to `max_calculator_rounds` (default 2) per response. If the model still asks for a calculation after a failed final attempt, the app returns an explicit failure message instead of an unverified number. Float results are rounded to 12 significant digits, so the model sees `64.8` rather than `64.80000000000001`.

### Calculator prompting

The system prompt explains when to use the calculator (only when a numeric result must be computed, not when a question merely mentions numbers, years, versions, or names) and its syntax. Short few-shot examples show a calculator call, the returned result, and a concise answer, plus one example that answers directly without the tool. A valid expression can still encode the wrong interpretation of a word problem, so the calculator verifies arithmetic for the supplied expression but not that the expression matches the question.

**Known limitation:** the 1.5B model sometimes copies numbers from the few-shot examples into calculator calls for unrelated questions, and sometimes skips the calculator and does arithmetic itself. Check calculator calls in the web UI's tool cards or in `calculator_calls.jsonl`.

## Conversation history

The web app saves conversations locally in `conversation_history.json` and shows them in the left sidebar. Select a conversation to reopen it, start a new conversation, or use its × button to delete it after confirming. Each turn stores the user message, assistant response, UTC timestamp, total response duration, calculator usage and results, model and generation settings, the accepted Best-of-N candidate, and score metadata for each candidate run. Metadata is stored separately from message text and is not added to the model's conversation prompt. The conversation file is ignored by Git because it contains local chat content. The command-line interface keeps its conversation history in memory for the current run only.

## Calculator safeguards

The calculator runs in a **separate, persistent worker process** (`tools/calculator_worker.py`). It starts when the app starts (while the models load), imports SymPy once, and is reused for every call, so a calculation typically returns in milliseconds. Each expression gets a hard compute timeout (`calculator_timeout_seconds`, default 2 seconds). If it is exceeded, the worker is killed and a replacement starts immediately. The worker imports only the calculator module, not torch or the other tools. These are resource controls, not an operating-system security sandbox. Expression evaluation uses **AST parsing** with limits intended to mitigate unsafe or pathological inputs:

- Maximum expression length: 512 characters
- Maximum AST node count: 100 operations
- Maximum AST depth: 20 nesting levels
- Maximum exponent magnitude: 10,000, enforced for both `^`/`**` and `pow()`
- Maximum integer size: 100,000 bits, checked *before* a power is computed
- Maximum output length: 2,000 characters

These restrictions mitigate risk while supporting practical mathematical operations. The calculator does not use Python `eval`; it evaluates a restricted subset of operations through a custom AST walker.

Each calculator call is also appended to `calculator_calls.jsonl` in the project directory. Records include the UTC timestamp, original question, expression, success or failure, result or error, and elapsed time. This local audit log is not inserted into the model prompt or conversation history and is ignored by Git.

The calculator parses a restricted Python-like math syntax; it does not call Python `eval`. It supports `+`, `-`, `*`, `/`, `//`, `%`, parentheses, `^` as exponentiation, and the constants `pi`, `e`, and `tau`. Trigonometric functions use radians. Numeric functions include `sqrt`, `log`, `pow`, `max`, `min`, `abs`, `sin`, `cos`, `tan`, `exp`, `ceil`, `floor`, and `round`; aggregate functions include `sum`, `prod`, and `mean`.

Selected SymPy operations are also available:

| Operation | Example |
| --- | --- |
| Derivative | `diff(x^3, x)` |
| Indefinite integral | `integrate(sin(x), x)` |
| Definite integral | `integrate(x^2, x, 0, 1)` |
| Limit | `limit(sin(x)/x, x, 0)` |
| Numeric approximation | `approx(sqrt(2), 30)` |

Inputs are restricted by expression length, syntax depth, exponent size, and result size. Symbolic evaluation runs in a separate process that is terminated when the time limit expires. These safeguards reduce risk but do not make every symbolic problem easy or guarantee that a returned mathematical result is correct; review important results.

## Retrieval-augmented generation (RAG)

When `enable_rag` is `True` (the default), each user message is first used as a query against a local retrieval index built from [`FreedomIntelligence/RAG-Instruct`](https://huggingface.co/datasets/FreedomIntelligence/RAG-Instruct). This dataset of Wikipedia-grounded questions with GPT-4o-written answers is far broader than the small dataset used previously.

### Building the index (streamed, not downloaded)

The dataset has one split (`train`, 40,541 rows; the original file is a 296 MB JSON). Only the first `max_rows` (default 12,000) are used, because embedding every long answer would be slow for MiniLM. Instead of downloading the dataset, the app **streams** those rows:

- It reads the Hub's automatic Parquet export (`revision="refs/convert/parquet"`). That file is stored in row groups of 1,000 rows, so streaming 12,000 rows fetches only the first 12 of 41 row groups.
- Only the `question` and `answer` columns are read. The large `documents` column (about 10 Wikipedia passages per row) is never transferred.
- Nothing is written to the Hugging Face dataset cache. If the Parquet export is unavailable, the app falls back to streaming the original JSON file, which is transferred in full but still not stored.

The console prints how many rows were loaded, for example `Loaded 12000 rows from FreedomIntelligence/RAG-Instruct (requested 12000).`. If the number differs from `max_rows` (for example because `max_rows` is larger than the split), startup stops with a `RuntimeError` (`RAGRowCountError`). This is the only RAG failure that stops the app.

Each `Question: …\nAnswer: …` pair is embedded once with `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, L2-normalized; MiniLM reads the first 256 tokens, so the question and the start of the answer drive retrieval). The index is cached in `tools/rag_cache/rag_qa_index.pt`, about 20 MB for 12,000 rows. The cache records the dataset, split, `max_rows`, and embedding model. If any of these change, the index is rebuilt automatically. It is loaded with `torch.load(..., weights_only=True)`.

### Retrieval

At query time, the user message is embedded with the same model and compared to the index by cosine distance ($D_{\cos} = 1 - \text{cosine similarity}$). Matches with $D_{\cos} \le$ `max_cosine_distance` (default `0.75`) are kept and sorted by distance ascending. The top `top_k` (default `3`) are formatted as a `[Wikipedia QA Reference Context]` block and prepended to the user message inside the chat prompt. Each answer is cut to `max_context_chars` (default 1,200) at a word boundary, so a few long answers cannot crowd out the conversation history. Retrieved context is treated as reference material only. It is not inserted into conversation history, and the model is not explicitly instructed to cite or obey it. The 0.75 threshold was chosen for the previous, shorter dataset and may need tuning.

In the web interface, each assistant turn's metadata records whether RAG was used (`rag_used`) and the retrieved matches (question, answer, distance, similarity), rendered as collapsible reference cards. The RAG index cache and embedding model download are local-only artifacts and are excluded from Git.

RAG retrieval runs once per user turn, before the Best-of-N generation batch, so its latency is paid once regardless of `best_of_n`. If the embedding model or dataset cannot be loaded (for example offline on a first run), the application logs a warning and continues without RAG rather than failing.

## Text-to-Speech (TTS) tool

The web interface includes text-to-speech functionality using **Kokoro ONNX**, a lightweight ONNX-based TTS engine that runs entirely on CPU (no CUDA required). The TTS system streams audio as the response is generated, providing real-time speech playback in the browser.

### How TTS works in this application

The TTS system operates as follows:

1. **Text Processing**: When a response is generated, the text is split into sentences or natural phrase boundaries for more natural-sounding speech.

2. **ONNX Inference**: Kokoro ONNX uses a neural network model trained on speech data to generate audio waveforms from text. The model runs on CPU using ONNX Runtime, making it accessible without CUDA requirements.

3. **Streaming Architecture**: Instead of generating the entire audio file upfront, the system streams audio chunks as they are synthesized. This is implemented using Server-Sent Events (SSE), allowing the browser to begin playback almost immediately while synthesis continues in the background.

4. **Voice Selection**: Different voice embeddings (stored in `voices-v1.0.bin`) modify the base model's output to produce distinct speaking styles, accents, and gender characteristics.

5. **Audio Encoding**: Generated audio samples are encoded as 16-bit PCM WAV format at 24 kHz sample rate, providing high-quality speech suitable for web playback.

### Features

- **Streaming synthesis**: Audio is generated and streamed sentence-by-sentence using Server-Sent Events (SSE)
- **Multiple voices**: 11 built-in voices (7 American English, 4 British English) with different accents and genders
- **Automatic model download**: Missing model files are downloaded from GitHub releases when the web app starts, in parallel with the LLM and RAG loading, and cached locally
- **No external dependencies**: Uses ONNX Runtime (CPU-only), no espeak-ng or other system dependencies required
- **24 kHz audio**: High-quality 16-bit PCM WAV output at 24 kHz sample rate

### Available voices

| Voice ID | Name | Gender | Accent | Language |
| --- | --- | --- | --- | --- |
| `af_heart` | Heart | Female | US | en-us |
| `af_sky` | Sky | Female | US | en-us |
| `af_bella` | Bella | Female | US | en-us |
| `af_sarah` | Sarah | Female | US | en-us |
| `af_nicole` | Nicole | Female | US | en-us |
| `am_adam` | Adam | Male | US | en-us |
| `am_michael` | Michael | Male | US | en-us |
| `bf_emma` | Emma | Female | UK | en-gb |
| `bf_isabella` | Isabella | Female | UK | en-gb |
| `bm_george` | George | Male | UK | en-gb |
| `bm_lewis` | Lewis | Male | UK | en-gb |

### Configuration

TTS settings are configured in `config.py` (`TTSConfig`):

| Setting | Default | Purpose |
| --- | --- | --- |
| `enabled` | `True` | Enable/disable TTS functionality |
| `default_voice` | `af_heart` | Default voice for synthesis |
| `speed` | `1.0` | Speech speed (0.5 to 2.0) |

### API endpoints

- `GET /tts/voices` - Returns the list of available voices
- `POST /tts/stream` with JSON `{"text": "...", "voice": "af_heart"}` - Streams synthesized audio as SSE events. The web UI uses this endpoint, so long answers are not limited by URL length.
- `GET /tts/stream?text=<text>&voice=<voice>` - Same stream for short texts and manual testing

An unknown voice or empty text returns HTTP 400. The web interface reads the stream with `fetch` and plays the chunks in order using the Web Audio API. Users can select different voices from the UI.

### Model files

Kokoro TTS model files are stored in `tools/tts_cache/`:
- `kokoro-v1.0.onnx` - The ONNX model (~326 MB)
- `voices-v1.0.bin` - Voice embeddings (~28 MB)

These files are downloaded from GitHub releases when the web app starts (in parallel with each other and with the LLM and RAG loading) and cached for subsequent runs. Each download is written to a `.part` file and renamed only when complete, so an interrupted download is retried instead of being mistaken for a finished file. The web app also loads Kokoro in the background at startup, so the first read-aloud does not wait for it.

### Version requirement

The TTS functionality requires `kokoro-onnx>=0.6.0`. Earlier versions (0.4.7-0.5.0) have a bug where the speed parameter is incorrectly passed as `int32` instead of `float32`, causing ONNX Runtime errors with newer model exports.

## Project files

- `cloud.py` — Claude provider: streamed requests with adaptive thinking and effort, the tool loop, refusal fallback, and error messages.
- `openrouter.py` — OpenRouter provider: model catalogue (names, effort levels, tool support, prices), streamed Chat Completions with reasoning and the web search tool loop, and error messages.
- `cloud_tools.py` — the tools shared by both cloud providers (`web_search`, `calculator`, `run_python`): definitions in each API's format, per-answer limits, parallel execution, the calculator audit log, and the system-prompt filling.
- `web_search.py` — the Tavily search behind the `web_search` tool.
- `tools/python_sandbox.py` and `tools/python_sandbox_worker.py` — the `run_python` sandbox: static checks, OS limits (Windows Job Object or POSIX resource limits), and the restricted child process.
- `common.py` — lightweight helpers (`utc_now`, `strip_think_tags`) that import nothing heavy.
- `prompts/system_prompt.md` — the cloud models' system prompt.
- `.env.example` — template for `.env` (API keys).
- `engine.py` — shared chat engine: parallel model loading, prompt construction, Best-of-N generation and selection, RAG retrieval, and the calculator flow. Used by both the CLI and the web app; turns run one at a time on the GPU.
- `llama_engine.py` — local GGUF models through llama.cpp, with streamed thinking.
- `run.py` — interactive command-line chat on top of the engine.
- `web_backend.py` — FastAPI chat API (`/chat/stream` Server-Sent Events, `/chat` JSON, `/models`, `/openrouter/models`), local conversation persistence, lazy loading of the local engine, and TTS streaming.
- `model_files.py` — startup check of which model files are missing, their sizes, and free disk space.
- `static/` — web chat UI with conversation history and per-turn calculator/candidate metadata.
- `config.py` — model, generation, scoring, calculator, RAG, TTS, and stop-sequence settings.
- `calibration.py` — temperature scaling, length-normalized candidate scoring, and the logits processor that records token log-probabilities during generation.
- `tools/calculator.py` — restricted arithmetic and SymPy calculus evaluator with AST-based validation, plus the persistent worker manager.
- `tools/calculator_worker.py` — the long-lived calculator worker process.
- `tools/rag.py` — streams the RAG dataset, builds and caches the embedding index, and retrieves matches.
- `tools/tts.py` — Kokoro ONNX text-to-speech engine with streaming synthesis and voice management.
- `requirements.txt` — Python dependencies.
- `LICENSE` — MIT License.

## How candidate selection works

For each sampled candidate, let the prompt be $x$, and let its generated token sequence be $y_1, \ldots, y_L$. At generation step $t$, the model produces a vocabulary-sized score vector $z_t \in \mathbb{R}^{|V|}$. In this implementation, $z_t$ is the score vector the sampler draws from, after generation-time processing: repetition penalty, then sampling temperature, then top-k/top-p filtering. A logits processor (`TokenLogProbRecorder` in `calibration.py`) runs last in that chain and records each sampled token's log-probability step by step, keeping only one `[N, vocabulary]` row in memory. (Transformers applies its own temperature/top-k/top-p after custom processors, so the engine applies those three itself to keep the recorder last.) This gives the same scores as keeping all per-step scores, which was verified to match exactly, without holding a multi-gigabyte tensor on the GPU. The candidate scorer applies a second temperature scaling, using the configured calibration temperature $T_{\mathrm{calib}} > 0$:

$$
p_t^{(T)}(v) = \mathrm{softmax}\!\left(\frac{z_t}{T_{\mathrm{calib}}}\right)_v
= \frac{\exp(z_{t,v}/T_{\mathrm{calib}})}
       {\sum_{u \in V}\exp(z_{t,u}/T_{\mathrm{calib}})},
\qquad v \in V.
$$

Here, $p_t^{(T)}(y_t)$ is the probability assigned at step $t$ to the token that the candidate actually generated. The code sums the log of those probabilities and divides by the number of unmasked generated tokens. If $M$ is the set of generated positions whose token ID is not the tokenizer's pad token ID, the implemented score is:

$$
S(x,y) = \frac{1}{|M|}\sum_{t \in M}\log p_t^{(T)}(y_t)
       = \frac{1}{|M|}\sum_{t \in M}
         \log\!\left(
           \frac{\exp(z_{t,y_t}/T_{\mathrm{calib}})}
                {\sum_{v \in V}\exp(z_{t,v}/T_{\mathrm{calib}})}
         \right).
$$

Among the $N$ candidates, the selected response is:

$$
y^* = \arg\max_{i=1,\ldots,N} S(x,y^{(i)}).
$$

The division by $|M|$ makes this a mean log-probability per scored token rather than a total log-probability, reducing the automatic preference for shorter sequences that a sum would create. Exponentiating the mean gives the geometric mean of the selected-token probabilities:

$$
G(x,y) = \exp(S(x,y))
        = \left(\prod_{t \in M}p_t^{(T)}(y_t)\right)^{1/|M|}.
$$

This value is what the CLI displays as `geom_mean_prob` (as a percentage). Higher $T_{\mathrm{calib}}$ softens the distribution and lower values make it peakier; it changes the scores and can change the ranking. Because $z_t$ already reflects generation-time processing, this score is specifically the likelihood under the processed generation scores after calibration scaling, not an independent evaluation using the model's unmodified logits. It is a model-based ranking signal, not a calibrated measure of factual correctness or answer quality. The score mask excludes every generated token whose ID equals `pad_token_id`. If a tokenizer uses the same ID for padding and EOS, the EOS token is therefore excluded as well. In the configured Qwen2.5-Coder-1.5B-Instruct tokenizer, padding is `<|endoftext|>` and the tokenizer's EOS is `<|im_end|>`, so the normal EOS token is distinct and remains part of the score; `<|endoftext|>` tokens are masked.

## Limitations and example session

Best-of-N selection ranks candidates using model token likelihoods, not factual verification. A high-scoring candidate can still contain errors, as in this recorded web-chat session from `conversation_history.json`. Candidate score output is omitted; the following is the user and assistant message text, with selected metadata noted.

![Web chat output for the Abraham Lincoln beard question](exampleoutput.png)

~~~text
You: Who suggested Abraham Lincoln grow a beard?

AI: Grace Bedell suggested Abraham Lincoln to grow a Beard.

You: What is the study of beetles called?

AI: The study of Beetles is called colepterology.

You: Why does this field of study matter

AI: Colepterologists study beetles because they help us understand their behavior, ecology, and evolution. They also use beetle research to develop new tools and techniques in various fields such as agriculture, medicine, and environmental science.

You: How does it contribute to our lives

AI: Beetle research contributes to our life by providing valuable information about the natural world and its inhabitants. It helps us better understand how different species interact with each other and how they adapt to changing environments. Additionally, beetle research can be used to develop sustainable agricultural practices that reduce pesticide usage and conserve biodiversity.
~~~

This session was recorded with the previous RAG dataset (`rag-datasets/rag-mini-wikipedia`). RAG supplied a near-exact Wikipedia QA match for the first two questions (cosine distances `0.1749` and `0.1622`), and both factual answers are essentially correct. The last two questions retrieved no context within the distance threshold and were answered from model parameters alone.

**Accuracy note:** The second answer misspells the field's name — the correct term is **coleopterology** (the model consistently writes "colepterology"/"Colepterologists" in later turns). The first answer is correct: 11-year-old Grace Bedell did suggest Lincoln grow a beard. This illustrates that RAG grounding and high candidate scores improve factual answers but do not guarantee correct spelling, terminology, or reasoning.

## Notes

- The implementation loads the full model onto the CUDA device; it does not use CPU offloading or split the model across devices.
- EOS ends generation normally. Configured stop strings are a fallback: the decoded output is cut where one appears at the start of a line (for example a fake `User:` turn), so ordinary text such as "the user: …" is not truncated. Generation itself may continue beyond a stop string until EOS or the token limit.
- The web server handles chat requests in a worker thread, so a long generation does not block TTS streaming or `/health`. On `/chat/stream`, failures arrive as an `error` event with a `detail` message (for example a missing or rejected API key); `/chat` returns HTTP 502 for cloud errors and 500 for other failures. A message sent to the local model while it is loading waits for the load to finish.

## License

This project is distributed under the MIT License. See `LICENSE` for details.
