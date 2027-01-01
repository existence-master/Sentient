"""Provider-agnostic LLM access.

One adapter (LiteLLM SDK) reaches Ollama, OpenAI, Anthropic, Gemini, OpenRouter,
Groq, local OpenAI-compatible servers, and so on, with native tool calling.

The rest of Sentient never mentions a provider: it asks for a *role*
(``primary``, ``fast``, ``embedding``...) and the provider resolves the role
to a model string plus a fallback chain from config.
"""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from sentient import secrets
from sentient.config.schema import ProviderConfig, SentientConfig
from sentient.llm.chatgpt import ChatGPTError
from sentient.llm.errors import Wait, is_tool_support_error, plain_error, waiting_helps
from sentient.llm.jobs import ModelJobs
from sentient.llm.locality import billing, current_source, local_only_message, runs_here
from sentient.llm.responses import ResponsesError

log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """``wait``: whether the same call may well work later (#669), and ``waits_for`` what for, in words
    (``llm/errors.waiting_helps``)."""

    wait: Wait = None
    waits_for: str = ""

    def waiting(self, helps: tuple[Wait, str]) -> ProviderError:
        self.wait, self.waits_for = helps
        return self


class PlainProviderError(ProviderError):
    """The message is a plain sentence that says what to do, for the user as is (the raw error is only logged)."""


class ModelRefused(PlainProviderError):
    """A model that is set up can't do this job (Claude Code in the background, for one). The message is a plain
    sentence that says what to change, for the user as is."""


class LocalOnlyRefused(ModelRefused):
    """Local only is on and this model runs outside this computer (#148): nothing was sent."""

    code = "local_only"


class BudgetReached(ModelRefused):
    """This month's model budget is used up, so a paid cloud model was not called (#148)."""

    code = "budget_reached"


class Stopped(PlainProviderError):
    """Stop everything ended this call before it started (a Claude Code call waiting its turn, #444): no fallback
    model is tried, since everything was meant to stop."""


class ProviderFailed(PlainProviderError):
    """A provider turned the request down for a known reason: out of credits, a rate limit, a bad key... (#280)."""


def _failure(exc: Exception, model: str) -> Exception:
    """What a failed model leaves for the user: a plain error for a known provider failure, else ``exc`` itself.
    Claude Code and ChatGPT plan errors are written for the user already."""
    if isinstance(exc, PlainProviderError):
        return exc
    if (isinstance(exc, ResponsesError | ChatGPTError) or (
        _provider_prefix(model) == CLAUDE_CODE and type(exc) is ProviderError
    )) and not is_tool_support_error(str(exc)):  # a tool refusal stays as is: chat answers without tools
        return ProviderFailed(str(exc))
    plain = plain_error(exc, model)
    return ProviderFailed(plain) if plain else exc


def _all_failed(role: str, errors: list[Exception]) -> ProviderError:
    """The error for a role whose every model failed: the last model's plain reason when Sentient knows it (when
    every model refused the job, why and what to do), else the general error."""
    if errors and all(isinstance(e, ModelRefused) for e in errors):
        return errors[0]  # keeps its kind (Local only, the budget) for the chat to show
    if errors and isinstance(errors[-1], PlainProviderError):
        return ProviderFailed(str(errors[-1]))
    return ProviderError(f"All models failed for role '{role}': {errors[-1] if errors else None}")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(self.arguments)},
        }


@dataclass
class StreamChunk:
    """What the provider yields while streaming."""

    text: str = ""
    thinking: str = ""
    done: bool = False
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    cost: float | None = None  # US dollars for this call when the provider knows the model's price


class LLMProvider(Protocol):
    """``role`` picks config (reasoning effort, fallbacks); ``model`` overrides the role's model."""

    async def stream(
        self, role: str, messages: list[dict], tools: list[dict] | None = None, *, model: str | None = None
    ) -> AsyncIterator[StreamChunk]: ...

    async def complete_json(self, role: str, messages: list[dict], *, model: str | None = None) -> Any: ...

    async def complete_text(self, role: str, messages: list[dict], *, model: str | None = None) -> str: ...

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]: ...

    def model_for(self, role: str) -> str: ...


def _provider_prefix(model: str) -> str:
    return model.split("/", 1)[0] if "/" in model else ""


# Providers LiteLLM has no prefix for, reached through its OpenAI-compatible client. ``nous/<model>`` is sent
# as ``openai/<model>`` to the provider's own address, with the key stored under ``nous``.
OPENAI_COMPATIBLE: dict[str, ProviderConfig] = {
    "nous": ProviderConfig(api_base="https://inference-api.nousresearch.com/v1", api_key_env="NOUS_API_KEY"),
}


def provider_config(config: SentientConfig, prefix: str) -> ProviderConfig | None:
    """The provider's settings from config, filled in with built-in defaults for OpenAI-compatible providers."""
    pc = config.models.providers.get(prefix)
    default = OPENAI_COMPATIBLE.get(prefix)
    if default is None or pc is None:
        return pc or default
    return ProviderConfig(api_base=pc.api_base or default.api_base, api_key_env=pc.api_key_env or default.api_key_env)


def litellm_model(model: str) -> str:
    """The model string LiteLLM understands: ``nous/x`` becomes ``openai/x``; everything else is unchanged."""
    prefix = _provider_prefix(model)
    return f"openai/{model.split('/', 1)[1]}" if prefix in OPENAI_COMPATIBLE else model


def _response_cost(litellm: Any, response: Any, model: str) -> float | None:
    """Price of one completion from LiteLLM's bundled price list; None when the model's price is unknown."""
    if response is None or not getattr(response, "usage", None):
        return None
    try:
        cost = litellm.completion_cost(completion_response=response, model=model)
    except Exception:  # unknown or local model: no price
        return None
    return float(cost) if cost else None


CACHE_PREFIXES = {"anthropic"}
CLAUDE_CODE = "claude-code"  # Claude through the user's own Claude Code (``claude-code/<model>``), not LiteLLM (#206)
CHATGPT = "chatgpt"  # ChatGPT plan models (``chatgpt/<model>``) go through the Responses API shim, not LiteLLM
# local servers whose context length Sentient can't know (LiteLLM's list has no entry for them)
UNLISTED_PREFIXES = {"lm_studio", "llamafile", "vllm", "hosted_vllm"}


def apply_prompt_cache(model: str, messages: list[dict], tools: list[dict] | None = None) -> tuple[list[dict], list[dict] | None]:
    """Anthropic prompt caching: mark the system prompt and the tool list with ``cache_control``.

    Returns new lists (the caller's are not mutated). Other providers get their inputs back unchanged.
    """
    if _provider_prefix(model) not in CACHE_PREFIXES:
        return messages, tools
    marker = {"type": "ephemeral"}
    out: list[dict] = []
    marked = False
    for m in messages:
        if not marked and m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str) and content:
                m = {**m, "content": [{"type": "text", "text": content, "cache_control": marker}]}
                marked = True
            elif isinstance(content, list) and content and isinstance(content[-1], dict):
                blocks = [*content[:-1], {**content[-1], "cache_control": marker}]
                m = {**m, "content": blocks}
                marked = True
        out.append(m)
    new_tools = tools
    if tools:
        new_tools = [*tools[:-1], {**tools[-1], "cache_control": marker}]
    return out, new_tools


class Meter(Protocol):
    """The app's spending service (``sentient.llm.spending``): the monthly budget and the usage table."""

    async def admit(self, model: str, role: str) -> None: ...

    async def record(self, model: str, role: str | None, usage: dict, cost: float | None, source: str) -> None: ...


class LiteLLMProvider:
    def __init__(self, config: SentientConfig, meter: Meter | None = None):
        self.config = config
        self.meter = meter  # set by the app: every call is checked against the budget and counted (#148)
        self._max_context: dict[str, int | None] = {}
        self._stand_ins_logged: set[tuple[str, str, str]] = set()  # (role, its model, stand-in) said once (#474)
        # one local model call at a time, chats first (#149); reads the config live, so Settings changes apply
        self.jobs = ModelJobs(lambda: self.config.models)

    @property
    def records_usage(self) -> bool:
        """True when this provider counts every call itself, so the agent loop doesn't count them again."""
        return self.meter is not None

    # ------------------------------------------------------------------ the gate before every request (#148)
    async def _admit(self, model: str, role: str) -> None:
        """Deterministic, before anything is sent: Local only refuses a model outside this computer (a fallback,
        a chat's own model, a task role or embeddings alike), then a used-up monthly budget refuses a paid one."""
        if self.config.models.local_only and not runs_here(self.config, model):
            raise LocalOnlyRefused(local_only_message(model))
        if self.meter is not None:
            await self.meter.admit(model, role)

    async def _count(self, model: str, role: str, usage: dict | None, cost: float | None) -> None:
        """Add one call to the usage table, with its price when known. Never fails the call."""
        if self.meter is None or not usage:
            return
        try:
            await self.meter.record(model, role, usage, cost, current_source())
        except Exception:
            log.exception("could not count usage for %s", model)

    # ------------------------------------------------------------------ resolution
    def model_for(self, role: str) -> str:
        roles = self.config.models.roles
        model = getattr(roles, role, None)
        if not model:
            model = roles.primary
        return model

    def _chain(self, role: str, model: str | None = None) -> list[str]:
        if model:  # an explicit pick is strict: no silent fallback to something else
            return [model]
        primary = self.model_for(role)
        fallbacks = self.config.models.fallbacks.get(role) or (
            self.config.models.fallbacks.get("primary", []) if role in {"planner", "executor", "vision", "voice"} else []
        )
        chain = [primary, *[m for m in fallbacks if m != primary]]
        from sentient.llm.claude_code import stand_ins

        spares = stand_ins(self.config, role, chain)
        if spares:  # the fast role is only on Claude Code, which would refuse its jobs (#474)
            if (role, chain[0], spares[0]) not in self._stand_ins_logged:
                self._stand_ins_logged.add((role, chain[0], spares[0]))
                log.info("the %s model %s can't do background work (Claude Code only answers chats), so %s does "
                         "its jobs (memory, summaries, titles)", role, chain[0], ", then ".join(spares))
            return spares
        return chain

    def _kwargs_for(self, model: str, role: str | None = None) -> dict:
        prefix = _provider_prefix(model)
        pc = provider_config(self.config, prefix)
        kwargs: dict[str, Any] = {"timeout": self.config.models.request_timeout_s}
        effort = self.config.models.reasoning.get(role or "")
        temp = self.config.models.temperature.get(role or "")
        if temp is not None:
            kwargs["temperature"] = temp
        local = prefix in {"ollama", "ollama_chat"}
        if effort and (effort != "none" or local):
            # Ollama maps this to its `think` flag (none -> off). Cloud models already answer without
            # extended thinking by default, and some reject "none", so it is only sent to local models.
            kwargs["reasoning_effort"] = effort
        if local and role:
            # Without num_ctx Ollama reads only 4096 tokens on most machines and silently drops the rest.
            models = self.config.models
            kwargs["num_ctx"] = models.context_length_per_role.get(role) or models.context_length
        if pc:
            if pc.api_base:
                kwargs["api_base"] = pc.api_base
            key = secrets.get_secret(prefix, pc.api_key_env)
            if key:
                kwargs["api_key"] = key
        return kwargs

    async def _call_kwargs(self, model: str, role: str) -> dict:
        """``_kwargs_for`` with Ollama's ``num_ctx`` capped at the model's own maximum."""
        kwargs = self._kwargs_for(model, role)
        if "num_ctx" in kwargs:
            limit = await self._model_max_context(model, kwargs.get("api_base"))
            if limit:
                kwargs["num_ctx"] = min(kwargs["num_ctx"], limit)
        return kwargs

    async def _model_max_context(self, model: str, api_base: str | None) -> int | None:
        """The model's maximum context from Ollama's /api/show, remembered per model. None when unknown."""
        import httpx

        base = (api_base or "http://localhost:11434").rstrip("/")
        key = f"{base}|{model}"
        if key in self._max_context:
            return self._max_context[key]
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.post(f"{base}/api/show", json={"model": model.split("/", 1)[1]})
                r.raise_for_status()
                info = r.json().get("model_info") or {}
        except Exception:
            return None  # not remembered: Ollama may simply not be up yet
        limit = next(
            (v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int) and v > 0), None
        )
        self._max_context[key] = limit
        return limit

    async def context_length(self, role: str) -> int | None:
        """The context length sent with this role's calls, or None when its model is not an Ollama model."""
        return (await self._call_kwargs(self.model_for(role), role)).get("num_ctx")

    async def context_window(self, role: str, model: str | None = None) -> int | None:
        """How many tokens ``model`` (default: the role's) reads at once in this role: the ``num_ctx`` sent to an
        Ollama model, or a cloud model's input window from LiteLLM's bundled list. None when unknown."""
        model = model or self.model_for(role)
        prefix = _provider_prefix(model)
        if prefix in {"ollama", "ollama_chat"}:
            models = self.config.models
            num_ctx = models.context_length_per_role.get(role) or models.context_length
            pc = provider_config(self.config, prefix)
            limit = await self._model_max_context(model, pc.api_base if pc else None)
            return min(num_ctx, limit) if limit else num_ctx
        if prefix == CHATGPT:  # from the plan's own model list when it gave one; LiteLLM's list doesn't apply
            from sentient.llm import chatgpt

            return chatgpt.context_window(model)
        if prefix in UNLISTED_PREFIXES:
            return None
        if prefix == CLAUDE_CODE:  # LiteLLM's list has no claude-code/<model>: map to the matching Anthropic one (#258)
            from sentient.llm import claude_code

            return claude_code.context_window(model)
        import litellm

        try:
            info = litellm.get_model_info(litellm_model(model))
        except Exception:  # not in LiteLLM's list
            return None
        window = info.get("max_input_tokens") or info.get("max_tokens")
        return int(window) if window else None

    # ------------------------------------------------------------------ streaming chat
    async def stream(
        self, role: str, messages: list[dict], tools: list[dict] | None = None, *, model: str | None = None
    ) -> AsyncIterator[StreamChunk]:
        import litellm

        litellm.drop_params = True
        litellm.suppress_debug_info = True
        errors: list[Exception] = []
        wait: tuple[Wait, str] = (None, "")
        override = model
        for model in self._chain(role, override):
            emitted = False
            try:
                await self._admit(model, role)
                if _provider_prefix(model) in {CHATGPT, CLAUDE_CODE}:
                    from sentient.llm import claude_code

                    other = (self._chatgpt_stream(model, role, messages, tools) if _provider_prefix(model) == CHATGPT
                             else claude_code.stream(self.config, model, role, messages, tools))
                    async for chunk in other:
                        emitted = emitted or bool(chunk.text or chunk.thinking)
                        if chunk.done:
                            await self._count(model, role, chunk.usage, None)  # on the user's plan: no price
                        yield chunk
                    return
                kwargs = await self._call_kwargs(model, role)
                if _provider_prefix(model) not in {"ollama", "ollama_chat"}:
                    # OpenAI-style streams leave out token usage unless asked; budgets and prices need it
                    kwargs["stream_options"] = {"include_usage": True}
                sent_messages, sent_tools = apply_prompt_cache(model, messages, tools)
                if sent_tools:
                    kwargs["tools"] = sent_tools
                    kwargs["tool_choice"] = "auto"
                # a local model is held for the whole stream; cancelling the caller (Stop) lets it go
                async with self.jobs.slot(model):
                    response = await litellm.acompletion(
                        model=litellm_model(model), messages=sent_messages, stream=True, **kwargs
                    )
                    chunks: list[Any] = []
                    in_think = False
                    finished = False
                    name_tool_calls = ToolCallNamer()
                    try:
                        async for chunk in response:
                            chunks.append(chunk)
                            delta = chunk.choices[0].delta if chunk.choices else None
                            if delta is None:
                                continue
                            name_tool_calls(delta)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if reasoning:
                                emitted = True
                                yield StreamChunk(thinking=reasoning, model=model)
                            text = delta.content or ""
                            if not text:
                                continue
                            # Models like qwen3 emit <think>...</think> inline; route it to the thinking stream.
                            pieces, in_think = split_think(text, in_think)
                            emitted = True
                            for piece, is_think in pieces:
                                if is_think:
                                    yield StreamChunk(thinking=piece, model=model)
                                else:
                                    yield StreamChunk(text=piece, model=model)
                        finished = True
                    finally:
                        aclose = getattr(response, "aclose", None)
                        if not finished and aclose is not None:
                            # stopped early (Stop, an error): end the request so the model really is free for the next
                            with contextlib.suppress(Exception):
                                await aclose()
                # the slot is free again before the last chunk: its caller runs tools that may call the model again
                full = litellm.stream_chunk_builder(chunks, messages=messages)
                tool_calls: list[ToolCall] = []
                msg = full.choices[0].message if full and full.choices else None
                for tc in (getattr(msg, "tool_calls", None) or []):
                    tool_calls.append(ToolCall(id=tc.id or f"call_{uuid.uuid4().hex[:12]}", name=tc.function.name,
                                               arguments=tool_arguments(tc.function.arguments)))
                usage = {}
                if full is not None and getattr(full, "usage", None):
                    usage = {
                        "prompt_tokens": full.usage.prompt_tokens or 0,
                        "completion_tokens": full.usage.completion_tokens or 0,
                    }
                cost = _response_cost(litellm, full, model)
                await self._count(model, role, usage, cost)
                yield StreamChunk(done=True, tool_calls=tool_calls, usage=usage, model=model, cost=cost)
                return
            except Exception as exc:
                failure = _failure(exc, model)
                errors.append(failure)
                helps = waiting_helps(exc, model)
                wait = helps if helps[0] else wait
                log.warning("model %s failed for role %s: %s", model, role, exc)
                if emitted:
                    # part of a reply already reached the user; switching models would duplicate it
                    if isinstance(failure, PlainProviderError):
                        raise ProviderFailed(str(failure)).waiting(helps) from exc
                    raise ProviderError(f"{model} stopped mid-reply: {exc}").waiting(helps) from exc
                if isinstance(exc, Stopped):
                    raise
                continue
        raise _all_failed(role, errors).waiting(wait)  # when waiting helps one of them, it helps the run

    # ------------------------------------------------------------------ ChatGPT plan (Responses API shim)
    async def _chatgpt_stream(
        self, model: str, role: str, messages: list[dict], tools: list[dict] | None
    ) -> AsyncIterator[StreamChunk]:
        """A ChatGPT plan model through the Responses API with the signed-in user's token (issue #205)."""
        from sentient.llm import chatgpt, responses

        effort = await chatgpt.reasoning_effort(self.config, model, self.config.models.reasoning.get(role))
        body = responses.request_body(model.split("/", 1)[1], messages, tools, reasoning_effort=effort)
        url, timeout = chatgpt.responses_url(self.config), self.config.models.request_timeout_s
        try:
            token = await chatgpt.access_token(self.config)
            events = await responses.open_stream(url, chatgpt.request_headers(token), body, timeout=timeout)
        except responses.ResponsesError as exc:
            if exc.status != 401:
                raise
            # the token stopped working early (signed out elsewhere, a new password): renew it once and retry
            token = await chatgpt.access_token(self.config, force_refresh=True)
            events = await responses.open_stream(url, chatgpt.request_headers(token), body, timeout=timeout)
        async for ev in events:
            if ev.get("done"):
                calls = [ToolCall(id=tc["id"] or f"call_{uuid.uuid4().hex[:12]}", name=tc["name"],
                                  arguments=tool_arguments(tc["arguments"])) for tc in ev["tool_calls"]]
                yield StreamChunk(done=True, tool_calls=calls, usage=ev["usage"], model=model)
            elif ev.get("thinking"):
                yield StreamChunk(thinking=ev["thinking"], model=model)
            elif ev.get("text"):
                yield StreamChunk(text=ev["text"], model=model)

    async def _chatgpt_text(self, model: str, role: str, messages: list[dict]) -> str:
        """Plan usage only streams, so text and JSON jobs collect the stream."""
        text = ""
        async for chunk in self._chatgpt_stream(model, role, messages, None):
            text += chunk.text
        return text

    async def _claude_code_text(self, model: str, role: str, messages: list[dict]) -> str:
        """A text or JSON job through Claude Code, only when it does everything (#444): the reply, collected."""
        from sentient.llm import claude_code

        text = ""
        async for chunk in claude_code.stream(self.config, model, role, messages, None):
            text += chunk.text
            if chunk.done:
                await self._count(model, role, chunk.usage, None)  # on the user's plan: no price
        return text

    # ------------------------------------------------------------------ non-streaming JSON
    async def complete_text(self, role: str, messages: list[dict], *, model: str | None = None) -> str:
        import re

        import litellm

        litellm.drop_params = True
        errors: list[Exception] = []
        override = model
        for model in self._chain(role, override):
            try:
                _refuse_claude_code(self.config, model, role)
                await self._admit(model, role)
                if _provider_prefix(model) == CHATGPT:
                    text = await self._chatgpt_text(model, role, messages)
                elif _provider_prefix(model) == CLAUDE_CODE:
                    text = await self._claude_code_text(model, role, messages)
                else:
                    kwargs = await self._call_kwargs(model, role)
                    sent, _ = apply_prompt_cache(model, messages)
                    async with self.jobs.slot(model):
                        resp = await litellm.acompletion(model=litellm_model(model), messages=sent, **kwargs)
                    await self._count(model, role, _usage_of(resp), _response_cost(litellm, resp, model))
                    text = resp.choices[0].message.content or ""
                return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            except Stopped:
                raise  # Stop everything: no fallback model
            except Exception as exc:
                errors.append(_failure(exc, model))
                log.warning("model %s failed for role %s: %s", model, role, exc)
        raise _all_failed(role, errors)

    async def complete_json(self, role: str, messages: list[dict], *, model: str | None = None) -> Any:
        import litellm

        litellm.drop_params = True
        errors: list[Exception] = []
        override = model
        for model in self._chain(role, override):
            try:
                _refuse_claude_code(self.config, model, role)
                await self._admit(model, role)
                if _provider_prefix(model) == CHATGPT:
                    return parse_json_loose(await self._chatgpt_text(model, role, messages))
                if _provider_prefix(model) == CLAUDE_CODE:
                    return parse_json_loose(await self._claude_code_text(model, role, messages))
                kwargs = await self._call_kwargs(model, role)
                # Ollama's JSON mode corrupts qwen3 output ({"{"name": ...); ask for plain text and parse loosely
                if _provider_prefix(model) not in {"ollama", "ollama_chat"}:
                    kwargs["response_format"] = {"type": "json_object"}
                sent, _ = apply_prompt_cache(model, messages)
                async with self.jobs.slot(model):
                    resp = await litellm.acompletion(model=litellm_model(model), messages=sent, **kwargs)
                await self._count(model, role, _usage_of(resp), _response_cost(litellm, resp, model))
                text = resp.choices[0].message.content or ""
                return parse_json_loose(text)
            except Stopped:
                raise  # Stop everything: no fallback model
            except Exception as exc:
                errors.append(_failure(exc, model))
                log.warning("model %s failed for role %s: %s", model, role, exc)
        raise _all_failed(role, errors)

    # ------------------------------------------------------------------ embeddings
    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        import litellm

        model = model or self.model_for("embedding")
        if _provider_prefix(model) == CLAUDE_CODE:
            from sentient.llm.claude_code import NO_EMBEDDINGS

            raise ProviderError(NO_EMBEDDINGS)
        if _provider_prefix(model) == CHATGPT:
            raise ProviderError("ChatGPT plans don't include embedding models. Pick a local or API embedding model.")
        await self._admit(model, "embedding")
        kwargs = self._kwargs_for(model)
        kwargs.pop("timeout", None)
        try:
            async with self.jobs.slot(model):
                resp = await litellm.aembedding(model=litellm_model(model), input=texts, **kwargs)
        except Exception as exc:
            plain = plain_error(exc, model)
            if plain is None:
                raise
            log.warning("embedding model %s failed: %s", model, exc)
            raise ProviderFailed(plain) from exc
        if billing(model) != "local":  # local embeddings run all the time and cost nothing: not counted
            await self._count(model, "embedding", _usage_of(resp), _response_cost(litellm, resp, model))
        return [d["embedding"] for d in resp.data]


# ---------------------------------------------------------------------- helpers
def _usage_of(resp: Any) -> dict[str, int]:
    """A response's token counts, or {} when the provider sent none."""
    u = getattr(resp, "usage", None)
    if not u:
        return {}
    get = u.get if isinstance(u, dict) else (lambda k: getattr(u, k, None))
    return {"prompt_tokens": int(get("prompt_tokens") or 0), "completion_tokens": int(get("completion_tokens") or 0)}


def _refuse_claude_code(config: SentientConfig, model: str, role: str) -> None:
    """Claude Code only writes chat replies (ADR 0022): text and JSON jobs run in the background, so they are refused
    unless it does everything (``models.claude_code_everywhere``, ADR 0032)."""
    if _provider_prefix(model) == CLAUDE_CODE:
        from sentient.llm.claude_code import unattended_refusal

        why = unattended_refusal(config, role)
        if why:
            raise ModelRefused(why)


def tool_arguments(raw: str | None) -> dict:
    """A tool call's JSON arguments, parsed loosely; ``{"_raw": ...}`` when they aren't an object."""
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        try:
            args = parse_json_loose(raw or "")
        except ValueError:
            args = {"_raw": raw}
    return args if isinstance(args, dict) else {"_raw": raw}


class ToolCallNamer:
    """Give every streamed tool call its own id and index before ``stream_chunk_builder`` assembles them (#509).

    Ollama 0.9.0 sends a call with no arguments (``{}``, such as ``browser_screenshot``) without an id, and LiteLLM's
    builder drops it: the model's call was lost and the round looked like an empty answer. It also sends parallel
    calls in separate chunks, each numbered index 0, and the builder groups by index: two calls became one (the last
    name, every call's arguments). A piece with a name starts a call; if its index is already taken it gets the next
    free one, and an index not yet used is kept even when it comes after a higher one. Pieces without a name (more of the arguments) follow their call. OpenAI-style streams, which number
    their calls, keep their ids and indexes."""

    def __init__(self) -> None:
        self.ours: dict[int, int] = {}  # the provider's index -> ours, for the call it is streaming now
        self.ids: dict[int, str] = {}  # our index -> that call's id
        self.next_free = 0

    def __call__(self, delta: Any) -> None:
        for tc in getattr(delta, "tool_calls", None) or []:
            theirs = getattr(tc, "index", None) or 0
            function = getattr(tc, "function", None)
            if getattr(function, "name", None):
                current = self.ours.get(theirs)
                same_call = current is not None and tc.id and self.ids.get(current) == tc.id
                if not same_call:
                    current = self.next_free if theirs in self.ids else theirs
                    self.ours[theirs] = current
                    self.next_free = max(self.next_free, current + 1)
                    self.ids[current] = tc.id = tc.id or f"call_{uuid.uuid4().hex[:12]}"
            tc.index = self.ours.get(theirs, theirs)


def split_think(text: str, in_think: bool) -> tuple[list[tuple[str, bool]], bool]:
    """Split a text delta on <think> / </think> boundaries.

    Returns ``([(piece, is_thinking), ...], state_after)``. Pieces are never empty.
    Tags split across two deltas are not handled; in practice Ollama emits them whole.
    """
    out: list[tuple[str, bool]] = []
    pos = 0
    state = in_think
    while pos < len(text):
        tag = "</think>" if state else "<think>"
        idx = text.find(tag, pos)
        if idx == -1:
            out.append((text[pos:], state))
            break
        if idx > pos:
            out.append((text[pos:idx], state))
        state = not state
        pos = idx + len(tag)
    return out, state


def _json_candidates(text: str) -> list[Any]:
    """Every complete JSON object/array embedded in ``text`` (outermost first)."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                obj, end = decoder.raw_decode(text, i)
                found.append(obj)
                i = end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return found


def parse_json_loose(text: str, expect_keys: tuple[str, ...] | list[str] | None = None) -> Any:
    """Parse JSON from a model reply, tolerating think tags, code fences, prose around the JSON,
    and corrupted wrappers like ``{"{"name": ...}`` that Ollama JSON mode produces with qwen3.

    With several candidates, prefers an object containing ``expect_keys``, then the largest object,
    then the largest array. Falls back to the optional ``json-repair`` package.
    """
    import re

    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    candidates = _json_candidates(cleaned)
    if candidates:
        def rank(obj: Any) -> tuple[int, int, int]:
            keys_hit = sum(1 for k in (expect_keys or ()) if isinstance(obj, dict) and k in obj)
            return (keys_hit, 1 if isinstance(obj, dict) else 0, len(json.dumps(obj, default=str)))

        return max(candidates, key=rank)
    try:
        import json_repair  # optional

        repaired = json_repair.loads(cleaned)
        if repaired not in ("", None, [], {}):
            return repaired
    except Exception:
        pass
    raise ValueError(f"Model did not return JSON: {text[:200]!r}")
