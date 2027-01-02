"""
Configure the OpenAI Agents SDK client for:
  1. Dual-Endpoint OpenAI-compatible mode (ST_STRONG_BASE_URL / ST_WEAK_BASE_URL),
     routing Weak student models (e.g. local vLLM `m4` / `Qwen3-1.7B`) to the Weak
     endpoint and Strong / Diagnoser / Patcher / Abstractor / Validator models
     (e.g. `qwen3.8-flash` or local `Qwen3-32B`) to the Strong endpoint.
  2. Azure OpenAI mode (AZURE_OPENAI_ENDPOINT).
  3. Standard OpenAI mode (OPENAI_API_KEY).

Call setup_openai() once at the start of each entry script that uses the
OpenAI Agents SDK (Runner.run / Runner.run_streamed).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_DIM = "\033[90m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_GREEN = "\033[32m"
_MAGENTA = "\033[35m"
_BOLD = "\033[1m"
_RESET = "\033[0m"

_PRINTED: set[tuple[str, str]] = set()
_ENV_LOADED = False


def _load_dotenv_if_present() -> None:
    """Load Skill-Transfer/.env (if present) without overriding existing env vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


def _detect_cli_model() -> str | None:
    """Inspect sys.argv for --model / --weak-model / --strong-model flags."""
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok in ("--model", "--agent-model") and i + 1 < len(argv):
            return argv[i + 1].strip()
        if tok.startswith("--model="):
            return tok.split("=", 1)[1].strip()
    return None


def _is_weak_model(model_name: str | None) -> bool:
    if not model_name:
        return False
    raw = os.getenv("ST_WEAK_MODELS", "m4,Qwen3-1.7B,Qwen/Qwen3-1.7B,Qwen3-1.7B-M4-merged")
    weak_set = {m.strip().lower() for m in raw.split(",") if m.strip()}
    return model_name.strip().lower() in weak_set


def _read_key_file(path_str: str) -> str:
    p = Path(path_str).expanduser()
    if not p.is_file():
        return ""
    txt = p.read_text(encoding="utf-8").strip()
    if "=" in txt:
        txt = txt.split("=", 1)[1].strip().strip('"').strip("'")
    return txt


def resolve_endpoint_for_model(model_name: str | None = None, label: str = "") -> dict[str, str]:
    """Return {'role', 'base_url', 'api_key', 'api_mode'} for a given model name."""
    _load_dotenv_if_present()
    eff_model = model_name or _detect_cli_model()

    # Weak endpoint check: only route to Weak when the requested model is in ST_WEAK_MODELS
    weak_url = os.getenv("ST_WEAK_BASE_URL", "").strip()
    strong_url = os.getenv("ST_STRONG_BASE_URL", "").strip() or os.getenv("OPENAI_BASE_URL", "").strip()

    if weak_url and _is_weak_model(eff_model):
        api_key = os.getenv("ST_WEAK_API_KEY", "EMPTY").strip() or "EMPTY"
        api_mode = os.getenv("ST_WEAK_API_MODE", "chat_completions").strip() or "chat_completions"
        return {
            "role": "weak",
            "model": eff_model or "",
            "base_url": weak_url.rstrip("/"),
            "api_key": api_key,
            "api_mode": api_mode,
        }

    if strong_url:
        api_key = os.getenv("ST_STRONG_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            key_file = os.getenv("ST_STRONG_API_KEY_FILE", "").strip()
            if key_file:
                api_key = _read_key_file(key_file)
        api_mode = os.getenv("ST_STRONG_API_MODE", "chat_completions").strip() or "chat_completions"
        return {
            "role": "strong",
            "model": eff_model or "",
            "base_url": strong_url.rstrip("/"),
            "api_key": api_key,
            "api_mode": api_mode,
        }

    return {"role": "default", "model": eff_model or "", "base_url": "", "api_key": "", "api_mode": ""}


def setup_openai(label: str = "", model_name: str | None = None) -> dict[str, str] | None:
    """Configure the OpenAI Agents SDK for Dual-Endpoint, Azure, or Standard OpenAI.

    Returns the resolved endpoint dict (with redacted key) when dual-endpoint mode
    is active, or None for standard/Azure mode.
    """
    _load_dotenv_if_present()
    tag = f"[{label}] " if label else ""

    # 1. Dual-endpoint OpenAI-compatible mode (ST_STRONG_BASE_URL / ST_WEAK_BASE_URL)
    cfg = resolve_endpoint_for_model(model_name=model_name, label=label)
    if cfg["role"] in ("weak", "strong") and cfg["base_url"]:
        if not cfg["api_key"]:
            raise EnvironmentError(
                f"{tag}Dual-endpoint ({cfg['role']}) requires an API key "
                f"(ST_STRONG_API_KEY / ST_STRONG_API_KEY_FILE / ST_WEAK_API_KEY)."
            )

        from openai import AsyncOpenAI
        from agents import set_default_openai_api, set_default_openai_client, set_tracing_disabled

        client = AsyncOpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
        set_default_openai_client(client, use_for_tracing=False)
        set_default_openai_api(cfg["api_mode"])
        set_tracing_disabled(True)

        key_hint = "EMPTY" if cfg["api_key"] == "EMPTY" else (cfg["api_key"][:6] + "..." + cfg["api_key"][-4:])
        banner_key = (f"dual-{cfg['role']}", label)
        if banner_key not in _PRINTED:
            _PRINTED.add(banner_key)
            color = _MAGENTA if cfg["role"] == "weak" else _CYAN
            print(
                f"{_DIM}[openai]{_RESET} {tag}{color}{_BOLD}Dual-Endpoint ({cfg['role'].upper()}){_RESET}"
                f"  model={cfg['model'] or 'default'}"
                f"  api={cfg['api_mode']}"
                f"  endpoint={color}{cfg['base_url']}{_RESET}"
                f"  key={_DIM}{key_hint}{_RESET}",
                file=sys.stderr,
            )
        return {**cfg, "api_key": key_hint}

    # 2. Azure OpenAI mode
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    if endpoint:
        api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                f"{tag}Azure mode requires AZURE_OPENAI_API_KEY (or OPENAI_API_KEY) to be set."
            )

        from openai import AsyncOpenAI
        from agents import set_default_openai_client, set_tracing_disabled

        base_url = endpoint.rstrip("/") + "/openai/v1/"
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        set_default_openai_client(client, use_for_tracing=False)
        set_tracing_disabled(True)

        key_hint = api_key[:8] + "..." + api_key[-4:]
        banner_key = ("azure", label)
        if banner_key not in _PRINTED:
            _PRINTED.add(banner_key)
            print(
                f"{_DIM}[openai]{_RESET} {tag}{_CYAN}{_BOLD}Azure OpenAI{_RESET}"
                f"  endpoint={_CYAN}{endpoint}{_RESET}"
                f"  key={_DIM}{key_hint}{_RESET}",
                file=sys.stderr,
            )
        return None

    # 3. Standard OpenAI mode
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print(
            f"{_YELLOW}WARNING:{_RESET} {tag}OPENAI_API_KEY is not set — API calls will fail.",
            file=sys.stderr,
        )
    else:
        key_hint = api_key[:8] + "..." + api_key[-4:]
        banner_key = ("openai", label)
        if banner_key not in _PRINTED:
            _PRINTED.add(banner_key)
            print(
                f"{_DIM}[openai]{_RESET} {tag}{_GREEN}Standard OpenAI{_RESET}"
                f"  key={_DIM}{key_hint}{_RESET}",
                file=sys.stderr,
            )
    return None
