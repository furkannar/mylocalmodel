"""Tools offered to the cloud models (Claude and OpenRouter).

- ``web_search``: Tavily, when TAVILY_API_KEY is set (web_search.py).
- ``calculator``: the same restricted calculator the local model uses
  (tools/calculator.py). It runs in a separate worker process with a time limit,
  accepts only whitelisted syntax, and loads sympy only when first used.
- ``run_python``: short verification scripts (numpy, sympy, scipy, mpmath) in a
  locked-down, short-lived process (tools/python_sandbox.py), used ReAct-style:
  think, run a small check, read the result, continue.

Each provider describes the tools in its own API format (``claude_tools`` /
``openai_tools``); running them, input validation, per-answer limits, the audit
log, and the UI events are shared.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from common import utc_now
from config import PROJECT_DIR, CloudConfig
from tools.python_sandbox import ALLOWED_IMPORTS, SandboxLimits, run_python
from web_search import (
    TOOL_DESCRIPTION as SEARCH_DESCRIPTION,
    TOOL_NAME as SEARCH_NAME,
    TOOL_PARAMETERS as SEARCH_PARAMETERS,
    WEB_SEARCH_WITH_TOOL,
    WEB_SEARCH_WITHOUT_TOOL,
    WebSearch,
    tavily_configured,
)

CALCULATOR_NAME = "calculator"
CALCULATOR_DESCRIPTION = (
    "Evaluate an arithmetic expression or symbolic calculus (derivatives, integrals, "
    "limits) exactly with SymPy and return the result. Use it to compute or check "
    "numbers and calculus instead of working them out by hand."
)
CALCULATOR_PARAMETERS = {
    "type": "object",
    "properties": {
        "expression": {
            "type": "string",
            "description": (
                "One expression, e.g. 'sqrt(2/(4*pi*1e-7*5.96e7*2*pi*60))', "
                "'diff(x^3*sin(x), x)', 'integrate(x*sin(x), x, 0, pi)', 'limit(sin(x)/x, x, 0)'."
            ),
        },
    },
    "required": ["expression"],
    "additionalProperties": False,
}
CALCULATOR_PROMPT = (
    "You have a `calculator` tool: a restricted evaluator (SymPy) for arithmetic and "
    "symbolic calculus. Use it to compute or check numeric results and derivatives, "
    "integrals, and limits whenever a slip would matter, instead of doing long "
    "arithmetic in your head; you don't need it for trivial arithmetic or purely "
    "conceptual answers. Expressions may use + - * / // % ** (or ^) and parentheses; "
    "the constants pi, e, and tau (floating-point values, so results that contain them "
    "come out numeric); and the functions sqrt, log (natural log; log(x, b) for base b), "
    "pow, abs, exp, sin, cos, tan (radians), ceil, floor, round, max, min, sum, prod, "
    "mean, diff(expr, x[, order]), integrate(expr, x[, lower, upper]), limit(expr, x, "
    "point), and approx(expr[, digits]). Write numbers like 5.96e7. Variables are "
    "allowed only inside diff, integrate, and limit. There is no infinity symbol, so "
    "improper integrals and limits at infinity are not supported. Treat the result as "
    "authoritative, and mention in your answer what you computed."
)


PYTHON_NAME = "run_python"
PYTHON_DESCRIPTION = (
    "Run a short Python script (numpy, sympy, scipy, mpmath, math, ...) in a locked-down "
    "sandbox and return what it prints. For verifying facts and calculations in a few "
    "seconds, not for long computations, files, or network access."
)
PYTHON_PARAMETERS = {
    "type": "object",
    "properties": {
        "purpose": {
            "type": "string",
            "description": "One short sentence saying what this script checks (shown to the user).",
        },
        "code": {
            "type": "string",
            "description": "The Python script. Print the results you need; a final bare expression is shown too.",
        },
    },
    "required": ["purpose", "code"],
    "additionalProperties": False,
}


def python_prompt(config: CloudConfig) -> str:
    return (
        "You have a `run_python` tool for short verification scripts. Work ReAct-style "
        "whenever a claim can be checked by computation: think about what would confirm or "
        "refute it, run a small script, read the output, then continue with the next check "
        "or answer. Good uses: checking a numeric result or a limiting case, testing a "
        "symbolic identity, derivative, integral, or series with SymPy (sympy.oo is "
        "infinity), eigenvalues and small linear algebra with NumPy, a quick numerical "
        "integral or ODE solve with SciPy, a dimensional or order-of-magnitude sanity check. "
        "Keep scripts light: a few seconds of work and small arrays; no long loops, "
        "large-scale simulations, plotting, files, or network (all blocked). Limits: about "
        f"{config.python_cpu_seconds:g} s of CPU time, {config.python_wall_seconds:g} s wall "
        f"time, {config.python_memory_mb} MB of memory, {config.python_max_runs} runs per "
        f"answer, output cut at {config.python_max_output_chars} characters. Allowed imports: "
        f"{', '.join(sorted(ALLOWED_IMPORTS))}. Each run starts fresh, so include everything "
        "a script needs. For a single expression, the calculator is simpler. In your answer, "
        "say briefly what you verified and what the check showed; if a check contradicts "
        "your reasoning, fix the reasoning rather than ignoring the result."
    )


def fill_system_prompt(template: str, identity: str, tools_text: str) -> str:
    """Fill the shared system prompt. The date changes once a day, so the prompt
    (and any provider-side cache of it) is stable within a session."""
    return (
        template
        .replace("{identity}", identity)
        .replace("{tools}", tools_text)
        .replace("{date}", date.today().strftime("%A, %B %d, %Y"))
    )


def validate_python_input(args) -> Optional[str]:
    if not isinstance(args, dict):
        return "Tool input must be a JSON object."
    if not isinstance(args.get("code"), str) or not args["code"].strip():
        return "'code' must be a non-empty string."
    if "purpose" in args and not isinstance(args["purpose"], str):
        return "'purpose' must be a string."
    unknown = set(args) - {"code", "purpose"}
    if unknown:
        return f"Unknown field(s): {', '.join(sorted(unknown))}."
    return None


def validate_calculator_input(args) -> Optional[str]:
    if not isinstance(args, dict):
        return "Tool input must be a JSON object."
    expression = args.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        return "'expression' must be a non-empty string."
    unknown = set(args) - {"expression"}
    if unknown:
        return f"Unknown field(s): {', '.join(sorted(unknown))}."
    return None


class CloudTools:
    def __init__(self, config: Optional[CloudConfig] = None, search: Optional[WebSearch] = None):
        self.config = config or CloudConfig()
        self.search = search or WebSearch(self.config.web_search_max_results, self.config.web_search_snippet_chars)
        self.log_path = PROJECT_DIR / "calculator_calls.jsonl"  # same audit log as the local model
        self.python_log_path = PROJECT_DIR / "python_runs.jsonl"
        self._python_lock = threading.Lock()  # one script at a time keeps memory use low
        self.python_limits = SandboxLimits(
            cpu_seconds=self.config.python_cpu_seconds,
            wall_seconds=self.config.python_wall_seconds,
            memory_mb=self.config.python_memory_mb,
            max_output_chars=self.config.python_max_output_chars,
            max_code_chars=self.config.python_max_code_chars,
        )

    # ------------------------------------------------------------------
    # Which tools a request gets, and how they are described
    # ------------------------------------------------------------------

    def enabled(self, model_supports_tools: bool = True) -> Dict[str, bool]:
        return {
            SEARCH_NAME: model_supports_tools and tavily_configured(),
            CALCULATOR_NAME: model_supports_tools and self.config.enable_calculator,
            PYTHON_NAME: model_supports_tools and self.config.enable_python,
        }

    def prompt(self, enabled: Dict[str, bool]) -> str:
        parts = [WEB_SEARCH_WITH_TOOL if enabled[SEARCH_NAME] else WEB_SEARCH_WITHOUT_TOOL]
        if enabled[CALCULATOR_NAME]:
            parts.append(CALCULATOR_PROMPT)
        if enabled.get(PYTHON_NAME):
            parts.append(python_prompt(self.config))
        return "\n\n".join(parts)

    @staticmethod
    def _definitions(enabled: Dict[str, bool]) -> List[Tuple[str, str, dict]]:
        tools = []
        if enabled[SEARCH_NAME]:
            tools.append((SEARCH_NAME, SEARCH_DESCRIPTION, SEARCH_PARAMETERS))
        if enabled[CALCULATOR_NAME]:
            tools.append((CALCULATOR_NAME, CALCULATOR_DESCRIPTION, CALCULATOR_PARAMETERS))
        if enabled.get(PYTHON_NAME):
            tools.append((PYTHON_NAME, PYTHON_DESCRIPTION, PYTHON_PARAMETERS))
        return tools

    def claude_tools(self, enabled: Dict[str, bool]) -> List[dict]:
        """Anthropic tool definitions (inputs stream eagerly; validated here before running)."""
        return [
            {"name": name, "description": description, "eager_input_streaming": True, "input_schema": schema}
            for name, description, schema in self._definitions(enabled)
        ]

    def openai_tools(self, enabled: Dict[str, bool]) -> List[dict]:
        """OpenAI-style function tool definitions (used by OpenRouter)."""
        return [
            {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}
            for name, description, schema in self._definitions(enabled)
        ]

    @property
    def max_requests(self) -> int:
        """Upper bound on API requests per answer (every tool round adds one)."""
        return (
            self.config.web_search_max_rounds + self.config.calculator_max_calls
            + self.config.python_max_runs + 3
        )

    # ------------------------------------------------------------------
    # Running tool calls
    # ------------------------------------------------------------------

    def run_calculator(self, args: Any, question: str = "", model: str = "") -> Tuple[dict, dict]:
        """Returns ({"content", "is_error"}, call record in the local model's format)."""
        expression = args.get("expression") if isinstance(args, dict) else None
        call = {"tool": CALCULATOR_NAME, "expression": expression if isinstance(expression, str) else "", "success": False}
        started = time.perf_counter()
        result = None
        error = validate_calculator_input(args)
        if error is None:
            from tools import calculator  # stdlib only here; sympy loads in the worker process
            try:
                result = calculator.calculate(expression, timeout=self.config.calculator_timeout_seconds)
            except Exception as exc:  # CalculatorError, TimeoutError, ValueError
                error = str(exc) or type(exc).__name__
        elapsed = time.perf_counter() - started
        call["elapsed_ms"] = round(elapsed * 1000)
        self._log(question, model, call["expression"], result, error, elapsed)
        if error is not None:
            call["error"] = error
            return {"content": f"Calculator error: {error}", "is_error": True}, call
        call["success"] = True
        call["result"] = str(result)
        return {"content": str(result), "is_error": False}, call

    def run_python(self, args: Any, question: str = "", model: str = "") -> Tuple[dict, dict]:
        """Run one verification script. Returns ({"content", "is_error"}, call record for the UI)."""
        code = args.get("code") if isinstance(args, dict) else None
        purpose = args.get("purpose") if isinstance(args, dict) else None
        call = {
            "tool": PYTHON_NAME,
            "purpose": purpose if isinstance(purpose, str) else "",
            "code": code if isinstance(code, str) else "",
            "success": False,
        }
        error = validate_python_input(args)
        if error is not None:
            call.update(error=error, elapsed_ms=0)
            return {"content": f"Error: {error}", "is_error": True}, call
        with self._python_lock:
            outcome = run_python(code, self.python_limits)
        call.update(
            success=outcome["ok"],
            stdout=outcome["stdout"],
            truncated=outcome["truncated"],
            error=outcome["error"],
            limit_hit=outcome["limit_hit"],
            elapsed_ms=outcome["elapsed_ms"],
            cpu_seconds=outcome["cpu_seconds"],
            peak_memory_mb=outcome["peak_memory_mb"],
        )
        self._log_python(question, model, call)

        lines = [f"Exit: {'success' if outcome['ok'] else 'error'}", "Output:", outcome["stdout"].rstrip() or "(no output)"]
        if outcome["truncated"]:
            lines.append(f"[Output truncated at {self.python_limits.max_output_chars} characters.]")
        if outcome["error"]:
            lines += ["Error:", outcome["error"]]
        resources = [f"{outcome['elapsed_ms'] / 1000:.2f} s wall"]
        if outcome["cpu_seconds"] is not None:
            resources.insert(0, f"{outcome['cpu_seconds']} s CPU")
        if outcome["peak_memory_mb"] is not None:
            resources.append(f"{outcome['peak_memory_mb']} MB peak memory")
        lines.append("Resources: " + ", ".join(resources) + ".")
        return {"content": "\n".join(lines), "is_error": not outcome["ok"]}, call

    def _log_python(self, question: str, model: str, call: dict) -> None:
        """Append to the local-only script audit log (ignored by Git)."""
        record = {"timestamp_utc": utc_now(), "model": model, "question": question,
                  **{k: v for k, v in call.items() if k != "tool"}}
        record["stdout"] = (record.get("stdout") or "")[:2_000]
        try:
            with self.python_log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"Warning: Could not write the Python run log: {exc}")

    def _log(self, question, model, expression, result, error, elapsed) -> None:
        """Append to the local-only calculator audit log (ignored by Git)."""
        record = {
            "timestamp_utc": utc_now(),
            "model": model,
            "question": question,
            "expression": expression,
            "success": error is None,
            "result": result,
            "error": error,
            "elapsed_seconds": round(elapsed, 6),
        }
        try:
            with self.log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"Warning: Could not write calculator audit log: {exc}")

    def run_batch(
        self,
        requested: Sequence[Tuple[str, Any]],
        used: Dict[str, int],
        enabled: Dict[str, bool],
        question: str = "",
        model: str = "",
    ) -> Iterator[dict]:
        """Answer one model message's tool calls, running them in parallel.

        ``requested`` holds (tool name, parsed input) pairs; ``used`` counts calls per
        tool so far this answer and is updated in place. Yields tool_call /
        tool_result UI events and returns (results in request order, call records).
        """
        limits = {
            SEARCH_NAME: self.config.web_search_max_rounds,
            CALCULATOR_NAME: self.config.calculator_max_calls,
            PYTHON_NAME: self.config.python_max_runs,
        }
        results: List[Optional[dict]] = [None] * len(requested)
        jobs = []
        for i, (name, args) in enumerate(requested):
            if not enabled.get(name):
                results[i] = {"content": f"Unknown tool: {name}", "is_error": True}
            elif used.get(name, 0) >= limits[name]:
                results[i] = {
                    "content": f"The {name} limit for this answer is reached. Answer with what you already have.",
                    "is_error": True,
                }
            else:
                used[name] = used.get(name, 0) + 1
                jobs.append(i)
                event = {"type": "tool_call", "tool": name}
                if isinstance(args, dict):
                    if name == SEARCH_NAME:
                        event["query"] = args.get("query")
                    elif name == PYTHON_NAME:
                        event["purpose"] = args.get("purpose")
                        event["code"] = args.get("code")
                    else:
                        event["expression"] = args.get("expression")
                yield event
        records: List[dict] = []
        if jobs:
            def run(i):
                name, args = requested[i]
                if name == SEARCH_NAME:
                    return self.search.run(args)
                if name == PYTHON_NAME:
                    return self.run_python(args, question, model)
                return self.run_calculator(args, question, model)

            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = {i: pool.submit(run, i) for i in jobs}
                for i in jobs:
                    result, call = futures[i].result()
                    results[i] = result
                    records.append(call)
                    yield {"type": "tool_result", **call}
        return results, records
