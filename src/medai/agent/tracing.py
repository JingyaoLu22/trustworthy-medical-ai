"""OpenTelemetry spans that follow the GenAI conventions, so any OTLP backend can show a run.

Spans carry names, timings and token counts. They never carry what the person wrote.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from medai import __version__

_tracer = trace.get_tracer("medai.agent", __version__)


def setup_tracing() -> bool:
    """Export spans when OTEL_EXPORTER_OTLP_ENDPOINT is set. Otherwise they cost almost nothing."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "medai"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


@contextmanager
def span(operation: str, target: str, **attributes: str | int) -> Iterator[Span]:
    """One step, e.g. `span("execute_tool", "search_notes")`."""
    with _tracer.start_as_current_span(f"{operation} {target}") as current:
        current.set_attribute("gen_ai.operation.name", operation)
        current.set_attributes({f"gen_ai.{k}": v for k, v in attributes.items()})
        yield current


def mark_failed(current: Span, reason: str) -> None:
    current.set_status(Status(StatusCode.ERROR, reason))
