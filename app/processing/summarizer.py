import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Protocol

import structlog
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment

from app.processing.exceptions import ProcessingError
from app.processing.model_config import ModelConfig

ROOT = Path(__file__).resolve().parent
logger = structlog.get_logger(__name__)


class Summarizer:
    def __init__(self, model, grammars, config: ModelConfig):
        self.model = model
        self.grammars = grammars
        self.config = config
        self.chunk_model: Summarizer | None = None
        self.prompt = json.loads((ROOT / "prompt.json").read_text())
        self.tags = yaml.safe_load((ROOT / "tags.yaml").read_text())["tags"]
        self.template = ImmutableSandboxedEnvironment().from_string(
            model.metadata["tokenizer.chat_template"]
        )

    def _tokens(self, text: str, intermediate: bool = False, short_note: bool = False):
        source = "<source>\n" + text.replace("<|", "< |") + "\n</source>"
        system = self.prompt["system"] + "\n\n"
        if intermediate:
            system += self.prompt["map_task"]
        else:
            system += (
                "<tag_options>\n"
                + "\n".join(f"{tag}: {meaning}" for tag, meaning in self.tags.items())
                + "\n</tag_options>\n\n"
            )
            rule = self.prompt["note_rule" if short_note else "article_rule"]
            system += self.prompt["final_task"].format(sentence_rule=rule)
        return self.chat_tokens(system, source)

    def chat_tokens(self, system: str, content: str) -> list[int]:
        rendered = self.template.render(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.model.tokenize(rendered.encode(), add_bos=False, special=True)

    def complete(
        self,
        tokens: list[int],
        grammar,
        *,
        attempt: int = 0,
        stop_event: Event | None = None,
    ):
        options = {}
        if stop_event is not None:
            options["stopping_criteria"] = lambda _tokens, _scores: stop_event.is_set()
        return self.model.create_completion(
            prompt=tokens,
            grammar=grammar,
            max_tokens=self.config.max_tokens,
            seed=self.config.seed + attempt,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
            min_p=self.config.min_p,
            stop=list(self.config.stop),
            **options,
        )

    def _fits(self, text: str, intermediate: bool = False) -> bool:
        return (
            len(self._tokens(text, intermediate)) + self.config.max_tokens
            <= self.config.context_size
        )

    def _generate(
        self, text: str, intermediate: bool = False, short_note: bool = False
    ):
        tokens = self._tokens(text, intermediate, short_note)
        log = logger.bind(phase="intermediate" if intermediate else "final")
        if len(tokens) + self.config.max_tokens > self.config.context_size:
            log.error(
                "model_context_exceeded",
                prompt_tokens=len(tokens),
                max_tokens=self.config.max_tokens,
                context_size=self.config.context_size,
            )
            raise ProcessingError(
                "The combined summary exceeds the model context. Use a larger context or a shorter source."
            )
        for attempt in range(2):
            started = time.perf_counter()
            log.info(
                "model_generation_started",
                attempt=attempt + 1,
                prompt_tokens=len(tokens),
                max_tokens=self.config.max_tokens,
                seed=self.config.seed + attempt,
            )
            try:
                response = self.complete(
                    tokens, self.grammars[intermediate], attempt=attempt
                )
            except Exception as exc:  # noqa: BLE001 - keep native error details out of saved notes.
                log.error(
                    "model_generation_failed",
                    attempt=attempt + 1,
                    error_type=type(exc).__name__,
                    duration_seconds=round(time.perf_counter() - started, 3),
                )
                raise ProcessingError("Local model generation failed.") from None
            finish_reason = None
            try:
                choice = response["choices"][0]
                finish_reason = choice["finish_reason"]
                result = json.loads(choice["text"])
                if finish_reason != "stop":
                    raise ValueError("generation_incomplete")
                keys = {"summary"} if intermediate else {"summary", "tags"}
                if not isinstance(result, dict) or set(result) != keys:
                    raise ValueError("invalid_fields")
                summary = result["summary"]
                if (
                    not isinstance(summary, str)
                    or not summary.strip()
                    or "\0" in summary
                ):
                    raise ValueError("invalid_summary")
                summary.encode("utf-8")
                if not intermediate:
                    tags = result["tags"]
                    if (
                        not isinstance(tags, list)
                        or len(tags) > 3
                        or any(
                            not isinstance(tag, str) or tag not in self.tags
                            for tag in tags
                        )
                        or len(set(tags)) != len(tags)
                    ):
                        raise ValueError("invalid_tags")
                usage = response.get("usage") or {}
                log.info(
                    "model_generation_completed",
                    attempt=attempt + 1,
                    duration_seconds=round(time.perf_counter() - started, 3),
                    finish_reason=finish_reason,
                    completion_tokens=usage.get("completion_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
                return result
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                reason = str(exc) if type(exc) is ValueError else type(exc).__name__
                log.warning(
                    "model_response_invalid",
                    attempt=attempt + 1,
                    reason=reason,
                    finish_reason=finish_reason,
                    retrying=attempt == 0,
                )
                if attempt:
                    raise ProcessingError(
                        "Local model returned an invalid or incomplete response after two attempts."
                    ) from None

    def _chunks(self, text: str) -> list[str]:
        if not self._fits("", True):
            raise ProcessingError(
                "The prompt exceeds the model context. Increase MODEL_CONTEXT_SIZE."
            )
        parts, pending = [], ""
        for paragraph in text.splitlines(keepends=True):
            while paragraph:
                if self._fits(pending + paragraph, True):
                    pending += paragraph
                    break
                if pending:
                    parts.append(pending)
                    pending = ""
                    continue
                low, high = 0, len(paragraph)
                while low < high:
                    middle = (low + high + 1) // 2
                    if self._fits(paragraph[:middle], True):
                        low = middle
                    else:
                        high = middle - 1
                if low == 0:
                    raise ProcessingError("The model context cannot fit source text.")
                parts.append(paragraph[:low])
                paragraph = paragraph[low:]
        if pending:
            parts.append(pending)
        return parts

    def summarize(self, text: str, *, article: bool = False) -> tuple[str, list[str]]:
        if not text.strip():
            raise ProcessingError("No source text to summarize.")
        short_note = len(text.split()) < 45
        started = time.perf_counter()
        prompt_tokens = len(self._tokens(text, short_note=short_note))
        logger.info(
            "summarization_started",
            source_characters=len(text),
            prompt_tokens=prompt_tokens,
        )
        fits = prompt_tokens + self.config.max_tokens <= self.config.context_size
        if fits and not article:
            result = self._generate(text, short_note=short_note)
        else:
            chunk_model = self.chunk_model or self
            logger.info("source_chunking_started")
            combined = text
            previous_count = None
            while True:
                parts = chunk_model._chunks(combined)
                if previous_count is not None and len(parts) >= previous_count:
                    raise ProcessingError(
                        "The combined summary exceeds the model context."
                    )
                previous_count = len(parts)
                logger.info("source_chunked", chunks=len(parts))
                sections = []
                for index, part in enumerate(parts, 1):
                    with structlog.contextvars.bound_contextvars(
                        chunk=index, chunks=len(parts)
                    ):
                        sections.append(chunk_model._generate(part, True)["summary"])
                combined = "\n\n".join(
                    f"Section {i + 1}: {s}" for i, s in enumerate(sections)
                )
                if self._fits(combined):
                    break
            result = self._generate(
                combined, short_note=article and short_note and fits
            )
        logger.info(
            "summarization_completed",
            duration_seconds=round(time.perf_counter() - started, 3),
            tag_count=len(result["tags"]),
        )
        return result["summary"], result["tags"]


class ModelLoader(Protocol):
    def __call__(self, path: str = "") -> Summarizer: ...


@contextmanager
def open_models(config: ModelConfig | None = None) -> Iterator[ModelLoader]:
    """Keep one model per resolved path open for the duration of the context."""
    config = config if config is not None else ModelConfig.from_env()
    models: dict[Path, Summarizer] = {}
    with ExitStack() as stack:

        def get_model(path: str = "") -> Summarizer:
            override_path = path.strip()
            model_path = override_path or config.model_path
            resolved = Path(model_path).resolve()
            if resolved not in models:
                if not model_path or not resolved.is_file():
                    logger.error(
                        "model_configuration_failed",
                        reason="model_file_not_found",
                        model_path=model_path,
                    )
                    if not override_path:
                        raise ValueError("Set MODEL_PATH to a local GGUF file.")
                    if override_path == config.chunk_model_path.strip():
                        raise ValueError("Set CHUNK_MODEL_PATH to a local GGUF file.")
                    raise ValueError("Set the model override to a local GGUF file.")
                models[resolved] = stack.enter_context(
                    _open_model(replace(config, model_path=str(resolved)))
                )
            return models[resolved]

        yield get_model


@contextmanager
def open_summarizer(config: ModelConfig | None = None) -> Iterator[Summarizer]:
    with open_models(config) as get_model:
        yield summary_models(get_model)


def summary_models(get_model: ModelLoader) -> Summarizer:
    summarizer = get_model()
    chunk_model = get_model(summarizer.config.chunk_model_path)
    if chunk_model is not summarizer:
        summarizer.chunk_model = chunk_model
    return summarizer


@contextmanager
def _open_model(config: ModelConfig) -> Iterator[Summarizer]:

    from llama_cpp import Llama, LlamaGrammar

    tags = yaml.safe_load((ROOT / "tags.yaml").read_text())["tags"]
    properties = {
        "summary": {"type": "string", "minLength": 1},
        "tags": {
            "type": "array",
            "items": {"type": "string", "enum": list(tags)},
            "maxItems": 3,
            "uniqueItems": True,
        },
    }
    grammars = {
        intermediate: LlamaGrammar.from_json_schema(
            json.dumps(
                {
                    "type": "object",
                    "properties": {"summary": properties["summary"]}
                    if intermediate
                    else properties,
                    "required": ["summary"] if intermediate else ["summary", "tags"],
                    "additionalProperties": False,
                }
            ),
            verbose=False,
        )
        for intermediate in (False, True)
    }
    started = time.perf_counter()
    logger.info(
        "model_loading",
        model_path=config.model_path,
        context_size=config.context_size,
        gpu_layers=config.gpu_layers,
        max_tokens=config.max_tokens,
        seed=config.seed,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        min_p=config.min_p,
    )
    try:
        model = Llama(
            model_path=config.model_path,
            n_ctx=config.context_size,
            n_gpu_layers=config.gpu_layers,
            n_threads=4,
            n_threads_batch=4,
            n_batch=256,
            seed=config.seed,
            verbose=False,
        )
    except Exception as exc:
        logger.error("model_load_failed", error_type=type(exc).__name__, error=str(exc))
        raise
    try:
        logger.info(
            "model_loaded",
            duration_seconds=round(time.perf_counter() - started, 3),
            gpu_layers=config.gpu_layers,
        )
        yield Summarizer(model, grammars, config)
    finally:
        model.close()
        logger.info("model_unloaded")
