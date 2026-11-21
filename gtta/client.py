"""Minimal synchronous Chat Completions transport with an auditable request ledger."""
import json
import os
import time
import urllib.error
import urllib.request

from .io import append_jsonl, digest
from .progress import event


class ModelError(RuntimeError):
    pass


class GenerationLimitError(ModelError):
    pass


class Client:
    def __init__(self, config, ledger, *, timeout_retry=None):
        self.config = config
        self.ledger = ledger
        self.timeout_retry = timeout_retry
        self.total_requests = 0
        if ledger.exists():
            with ledger.open(encoding="utf-8") as stream:
                self.total_requests = sum(bool(line.strip()) for line in stream)

    def _sampling(self, role):
        """Per-role generation params; roles may override or omit (null) them.

        Official stages sample differently: goal synthesis runs at temperature 1.0
        with top_p 0.95, bfcl generate defaults to 0.001, and reasoning models
        accept no temperature at all.
        """
        override = self.config.get("sampling", {}).get(role, {})
        params = {"temperature": override.get("temperature", self.config.get("temperature")),
                  "top_p": override.get("top_p")}
        return {name: value for name, value in params.items() if value is not None}

    def complete(self, messages, role, tag, max_tokens=None, allow_empty=False):
        cfg = self.config
        if self.total_requests >= cfg["max_requests"]:
            raise ModelError(f"Run request budget reached ({cfg['max_requests']})")
        model = cfg["models"][role]
        key_env = cfg.get("api_key_env")
        key = os.environ.get(key_env, "") if key_env else ""
        if not key and cfg.get("require_api_key", True):
            raise ModelError(f"Missing API key: configure {key_env or 'llm.api_key_env'}")
        sampling = self._sampling(role)
        payload = {"model": model, "messages": messages, "stream": False, **sampling}
        limit = max_tokens if max_tokens is not None else cfg.get("max_tokens")
        if limit is not None:
            payload["max_tokens"] = limit
        payload.update(cfg.get("extra_body", {}))
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if cfg.get("ignore_proxy") else urllib.request.build_opener()
        retries = cfg.get("retries", 2)
        timeout_retries, timeout_delay = self.timeout_retry or (retries, None)
        attempts = max(retries, timeout_retries) + 1
        for attempt in range(attempts):
            if self.total_requests >= cfg["max_requests"]:
                raise ModelError("Run request budget reached during retry")
            self.total_requests += 1
            started = time.monotonic()
            record = {"tag": tag, "role": role, "requested_model": model,
                      "request_sha256": digest(payload), "messages": messages, "attempt": attempt,
                      "sampling": sampling, "max_tokens": payload.get("max_tokens")}
            event("request", f"START {tag}; model={model}; attempt={attempt + 1}/{attempts}")
            delay = min(2 ** attempt, 8)
            try:
                req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/chat/completions",
                                             data=json.dumps(payload).encode(), headers=headers)
                with opener.open(req, timeout=cfg["timeout_seconds"]) as response:
                    data = json.load(response)
                choice = data["choices"][0]
                finish = choice.get("finish_reason")
                text = choice["message"].get("content") or ""
                record.update(actual_model=data.get("model"), usage=data.get("usage"),
                              response_id=data.get("id"), finish_reason=finish,
                              response=text, latency_seconds=time.monotonic() - started, status="ok")
                append_jsonl(self.ledger, record)
                usage = data.get("usage") or {}
                outcome = "INCOMPLETE" if finish in ("abort", "length") else "DONE"
                event("request", f"{outcome} {tag}; finish={finish}; "
                      f"tokens={usage.get('prompt_tokens', '?')}+{usage.get('completion_tokens', '?')}; "
                      f"{time.monotonic() - started:.1f}s")
                if finish == "length":
                    raise GenerationLimitError(f"Truncated model response: {tag}; increase max_tokens in a new run")
                if finish == "abort":
                    raise ModelError(f"Model server aborted response: {tag}")
                if not text.strip():
                    # Reasoning backends occasionally stop with empty content.
                    if allow_empty:
                        # Official semantics: an undecodable step response just ends the turn.
                        return text
                    if attempt >= retries:
                        raise ModelError(f"Empty model response: {tag}")
                else:
                    return text
            except urllib.error.HTTPError as e:
                # Avoid logging server bodies, which may contain sensitive material.
                record.update(status="http_error", http_status=e.code,
                              latency_seconds=time.monotonic() - started)
                append_jsonl(self.ledger, record)
                event("request", f"FAILED {tag}; HTTP {e.code}")
                if e.code not in (429, 500, 502, 503, 504) or attempt >= retries:
                    raise ModelError(f"HTTP {e.code} from model endpoint ({tag}); check credentials/endpoint") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                is_timeout = isinstance(getattr(e, "reason", e), TimeoutError)
                record.update(status="transport_error", error_type=type(e).__name__,
                              latency_seconds=time.monotonic() - started)
                append_jsonl(self.ledger, record)
                event("request", f"FAILED {tag}; {type(e).__name__}")
                if attempt >= (timeout_retries if is_timeout else retries):
                    raise ModelError(f"Transport failed: {type(e).__name__} ({tag})") from None
                if is_timeout and timeout_delay is not None:
                    delay = timeout_delay
            event("request", f"RETRY {tag}; waiting {delay}s")
            time.sleep(delay)
