"""
chain-probe: Step-level semantic fault isolation for multi-step LLM pipelines.

Decorates pipeline steps with @probe, runs CASCADE analysis to distinguish
the step that CAUSED a failure from downstream steps that inherited bad input.
Framework-agnostic. Zero hard dependencies.
"""

from __future__ import annotations

__version__ = "0.1.0"

import dataclasses
import enum
import hashlib
import json
import sqlite3
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


# ─── Enums ───────────────────────────────────────────────────────────────────


class StepVerdict(str, enum.Enum):
    """Verdict for a single step in the pipeline."""
    PASS = "pass"
    FAIL = "fail"
    DEGRADED = "degraded"
    SKIPPED = "skipped"


class FaultType(str, enum.Enum):
    """Classification of fault origin."""
    ROOT_CAUSE = "root_cause"
    INHERITED = "inherited"
    INDEPENDENT = "independent"
    UNCLEAR = "unclear"


class PipelineVerdict(str, enum.Enum):
    """Overall pipeline verdict."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"


# ─── Data Models ─────────────────────────────────────────────────────────────


@dataclass
class StepInput:
    """Captured input to a pipeline step."""
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    fingerprint: str = ""

    def __post_init__(self):
        if not self.fingerprint:
            raw = json.dumps({"a": str(self.args), "k": str(self.kwargs)}, sort_keys=True)
            self.fingerprint = hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class StepOutput:
    """Captured output from a pipeline step."""
    value: Any = None
    fingerprint: str = ""
    error: Optional[str] = None

    def __post_init__(self):
        if not self.fingerprint and self.value is not None:
            raw = json.dumps(str(self.value), sort_keys=True)
            self.fingerprint = hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class StepRecord:
    """Complete record of a single step execution."""
    step_name: str
    step_index: int
    input: StepInput
    output: StepOutput
    duration_ms: float = 0.0
    verdict: StepVerdict = StepVerdict.PASS
    fault_type: FaultType = FaultType.UNCLEAR
    validator_score: Optional[float] = None
    validator_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "step_name": self.step_name,
            "step_index": self.step_index,
            "input_fingerprint": self.input.fingerprint,
            "output_fingerprint": self.output.fingerprint,
            "error": self.output.error,
            "duration_ms": round(self.duration_ms, 2),
            "verdict": self.verdict.value,
            "fault_type": self.fault_type.value,
            "validator_score": self.validator_score,
            "validator_reason": self.validator_reason,
        }


@dataclass
class CascadeResult:
    """Result of CASCADE fault analysis across all steps."""
    pipeline_name: str
    steps: list[StepRecord] = field(default_factory=list)
    root_cause_step: Optional[str] = None
    root_cause_index: Optional[int] = None
    pipeline_verdict: PipelineVerdict = PipelineVerdict.HEALTHY
    analysis_duration_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.pipeline_verdict == PipelineVerdict.HEALTHY

    @property
    def failed_steps(self) -> list[StepRecord]:
        return [s for s in self.steps if s.verdict in (StepVerdict.FAIL, StepVerdict.DEGRADED)]

    @property
    def root_cause(self) -> Optional[StepRecord]:
        if self.root_cause_index is not None:
            return self.steps[self.root_cause_index]
        return None

    def to_dict(self) -> dict:
        return {
            "pipeline_name": self.pipeline_name,
            "pipeline_verdict": self.pipeline_verdict.value,
            "root_cause_step": self.root_cause_step,
            "root_cause_index": self.root_cause_index,
            "total_steps": len(self.steps),
            "failed_steps": len(self.failed_steps),
            "analysis_duration_ms": round(self.analysis_duration_ms, 2),
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        lines = [
            f"Pipeline: {self.pipeline_name}",
            f"Verdict: {self.pipeline_verdict.value.upper()}",
            f"Steps: {len(self.steps)} total, {len(self.failed_steps)} failed",
        ]
        if self.root_cause_step:
            lines.append(f"Root cause: step {self.root_cause_index} ({self.root_cause_step})")
        lines.append("")
        for s in self.steps:
            marker = "✓" if s.verdict == StepVerdict.PASS else "✗"
            fault = f" [{s.fault_type.value}]" if s.verdict != StepVerdict.PASS else ""
            score = f" score={s.validator_score:.2f}" if s.validator_score is not None else ""
            lines.append(f"  {marker} [{s.step_index}] {s.step_name}: "
                         f"{s.verdict.value}{fault}{score}")
            if s.validator_reason:
                lines.append(f"      reason: {s.validator_reason}")
            if s.output.error:
                lines.append(f"      error: {s.output.error}")
        return "\n".join(lines)


# ─── Step Registry & @probe Decorator ────────────────────────────────────────


class _StepDef:
    """Internal definition of a probed step."""

    def __init__(
        self,
        func: Callable,
        name: str,
        validator: Optional[Callable] = None,
        threshold: float = 0.5,
    ):
        self.func = func
        self.name = name
        self.validator = validator
        self.threshold = threshold


class Pipeline:
    """
    A probed pipeline. Register steps with @pipeline.probe, then run
    pipeline.cascade() to execute all steps and perform fault analysis.
    """

    def __init__(self, name: str = "default"):
        self.name = name
        self._steps: list[_StepDef] = []

    def probe(
        self,
        name: Optional[str] = None,
        validator: Optional[Callable] = None,
        threshold: float = 0.5,
    ) -> Callable:
        """
        Decorator to register a function as a pipeline step.

        Args:
            name: Step name (defaults to function name).
            validator: Optional callable(input, output) -> (score: float, reason: str).
                       Score 0.0-1.0. Below threshold = FAIL.
            threshold: Minimum validator score to pass (default 0.5).
        """
        def decorator(func: Callable) -> Callable:
            step_name = name or func.__name__
            self._steps.append(_StepDef(
                func=func,
                name=step_name,
                validator=validator,
                threshold=threshold,
            ))
            return func
        return decorator

    def add_step(
        self,
        func: Callable,
        name: Optional[str] = None,
        validator: Optional[Callable] = None,
        threshold: float = 0.5,
    ) -> None:
        """Imperatively add a step (alternative to @probe decorator)."""
        step_name = name or getattr(func, "__name__", f"step_{len(self._steps)}")
        self._steps.append(_StepDef(
            func=func,
            name=step_name,
            validator=validator,
            threshold=threshold,
        ))

    @property
    def step_count(self) -> int:
        return len(self._steps)

    @property
    def step_names(self) -> list[str]:
        return [s.name for s in self._steps]

    def cascade(self, initial_input: Any = None) -> CascadeResult:
        """
        Execute the full pipeline and perform CASCADE fault analysis.

        Each step receives the output of the previous step.
        After execution, fault analysis classifies each failure as
        ROOT_CAUSE or INHERITED.

        Args:
            initial_input: Input to the first step.

        Returns:
            CascadeResult with full step records and fault classification.
        """
        analysis_start = time.monotonic()
        records: list[StepRecord] = []
        current_input = initial_input
        has_upstream_failure = False

        for idx, step_def in enumerate(self._steps):
            step_input = StepInput(args=(current_input,))
            step_start = time.monotonic()

            try:
                result = step_def.func(current_input)
                step_output = StepOutput(value=result)
                duration = (time.monotonic() - step_start) * 1000

                # Run validator if present
                score = None
                reason = ""
                verdict = StepVerdict.PASS

                if step_def.validator is not None:
                    try:
                        val_result = step_def.validator(current_input, result)
                        if isinstance(val_result, tuple) and len(val_result) == 2:
                            score, reason = val_result
                        elif isinstance(val_result, (int, float)):
                            score = float(val_result)
                            reason = ""
                        else:
                            score = float(val_result)
                            reason = ""

                        score = max(0.0, min(1.0, float(score)))
                        if score < step_def.threshold:
                            verdict = StepVerdict.FAIL
                        elif score < step_def.threshold + 0.2:
                            verdict = StepVerdict.DEGRADED
                    except Exception as ve:
                        reason = f"Validator error: {ve}"
                        verdict = StepVerdict.DEGRADED

                record = StepRecord(
                    step_name=step_def.name,
                    step_index=idx,
                    input=step_input,
                    output=step_output,
                    duration_ms=duration,
                    verdict=verdict,
                    validator_score=score,
                    validator_reason=reason,
                )
                records.append(record)
                current_input = result

            except Exception as e:
                duration = (time.monotonic() - step_start) * 1000
                step_output = StepOutput(error=str(e))
                record = StepRecord(
                    step_name=step_def.name,
                    step_index=idx,
                    input=step_input,
                    output=step_output,
                    duration_ms=duration,
                    verdict=StepVerdict.FAIL,
                )
                records.append(record)
                # Continue pipeline with None to detect downstream failures
                current_input = None

        # ─── CASCADE Fault Analysis ──────────────────────────────────────
        records = _cascade_analyze(records)

        # Determine pipeline verdict
        any_fail = any(r.verdict == StepVerdict.FAIL for r in records)
        any_degraded = any(r.verdict == StepVerdict.DEGRADED for r in records)

        if any_fail:
            pipeline_verdict = PipelineVerdict.FAILED
        elif any_degraded:
            pipeline_verdict = PipelineVerdict.DEGRADED
        else:
            pipeline_verdict = PipelineVerdict.HEALTHY

        # Find root cause
        root_cause_step = None
        root_cause_index = None
        for r in records:
            if r.fault_type == FaultType.ROOT_CAUSE:
                root_cause_step = r.step_name
                root_cause_index = r.step_index
                break

        analysis_duration = (time.monotonic() - analysis_start) * 1000

        return CascadeResult(
            pipeline_name=self.name,
            steps=records,
            root_cause_step=root_cause_step,
            root_cause_index=root_cause_index,
            pipeline_verdict=pipeline_verdict,
            analysis_duration_ms=analysis_duration,
        )


def _cascade_analyze(records: list[StepRecord]) -> list[StepRecord]:
    """
    CASCADE fault analysis: distinguish root cause from inherited failures.

    Algorithm:
    1. Find the first failing step — this is the ROOT_CAUSE candidate.
    2. Any subsequent failures whose input fingerprint matches the root cause's
       output fingerprint (or whose input came from a failed step) are INHERITED.
    3. Subsequent failures with fresh input fingerprints are INDEPENDENT.
    4. Steps that pass retain fault_type = UNCLEAR (not applicable).
    """
    if not records:
        return records

    first_failure_idx: Optional[int] = None
    failed_indices: set[int] = set()

    # First pass: find first failure
    for r in records:
        if r.verdict in (StepVerdict.FAIL, StepVerdict.DEGRADED):
            if first_failure_idx is None:
                first_failure_idx = r.step_index
            failed_indices.add(r.step_index)

    if first_failure_idx is None:
        # No failures — all clear
        for r in records:
            r.fault_type = FaultType.UNCLEAR
        return records

    # Second pass: classify
    for r in records:
        if r.verdict in (StepVerdict.PASS, StepVerdict.SKIPPED):
            r.fault_type = FaultType.UNCLEAR
            continue

        if r.step_index == first_failure_idx:
            r.fault_type = FaultType.ROOT_CAUSE
        elif r.step_index > first_failure_idx:
            # Check if input came from a failed step (the previous step failed)
            prev_idx = r.step_index - 1
            if prev_idx in failed_indices:
                r.fault_type = FaultType.INHERITED
            else:
                r.fault_type = FaultType.INDEPENDENT
        else:
            # Failure before the "first" failure shouldn't happen with this logic
            r.fault_type = FaultType.INDEPENDENT

    return records


# ─── Convenience Functions ───────────────────────────────────────────────────


def create_pipeline(name: str = "default") -> Pipeline:
    """Create a new probed pipeline."""
    return Pipeline(name=name)


def run_cascade(
    steps: list[Callable],
    initial_input: Any = None,
    pipeline_name: str = "default",
    validators: Optional[dict[int, Callable]] = None,
    thresholds: Optional[dict[int, float]] = None,
) -> CascadeResult:
    """
    Convenience function: run CASCADE analysis on a list of callables.

    Args:
        steps: List of callables, each receiving previous step's output.
        initial_input: Input to the first step.
        pipeline_name: Name for the pipeline.
        validators: Optional dict mapping step index to validator callable.
        thresholds: Optional dict mapping step index to threshold float.

    Returns:
        CascadeResult with fault analysis.
    """
    validators = validators or {}
    thresholds = thresholds or {}

    pipeline = Pipeline(name=pipeline_name)
    for idx, step_fn in enumerate(steps):
        pipeline.add_step(
            func=step_fn,
            name=getattr(step_fn, "__name__", f"step_{idx}"),
            validator=validators.get(idx),
            threshold=thresholds.get(idx, 0.5),
        )

    return pipeline.cascade(initial_input)


# ─── Store (SQLite) ──────────────────────────────────────────────────────────


class ProbeStore:
    """SQLite store for cascade results history."""

    def __init__(self, db_path: str | Path = "chain_probe.db"):
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_tables()

    def _ensure_tables(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS cascade_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pipeline_name TEXT NOT NULL,
                pipeline_verdict TEXT NOT NULL,
                root_cause_step TEXT,
                root_cause_index INTEGER,
                total_steps INTEGER NOT NULL,
                failed_steps INTEGER NOT NULL,
                analysis_duration_ms REAL NOT NULL,
                run_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._conn.commit()

    def save(self, result: CascadeResult) -> int:
        cur = self._conn.execute(
            """INSERT INTO cascade_runs
               (pipeline_name, pipeline_verdict, root_cause_step, root_cause_index,
                total_steps, failed_steps, analysis_duration_ms, run_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.pipeline_name,
                result.pipeline_verdict.value,
                result.root_cause_step,
                result.root_cause_index,
                len(result.steps),
                len(result.failed_steps),
                result.analysis_duration_ms,
                result.to_json(),
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def get_history(self, pipeline_name: str, limit: int = 10) -> list[dict]:
        cur = self._conn.execute(
            """SELECT id, pipeline_verdict, root_cause_step, total_steps,
                      failed_steps, created_at
               FROM cascade_runs WHERE pipeline_name = ?
               ORDER BY created_at DESC LIMIT ?""",
            (pipeline_name, limit),
        )
        return [
            {
                "id": row[0],
                "verdict": row[1],
                "root_cause": row[2],
                "total_steps": row[3],
                "failed_steps": row[4],
                "created_at": row[5],
            }
            for row in cur.fetchall()
        ]

    def get_run(self, run_id: int) -> Optional[dict]:
        cur = self._conn.execute(
            "SELECT run_json FROM cascade_runs WHERE id = ?", (run_id,)
        )
        row = cur.fetchone()
        if row:
            return json.loads(row[0])
        return None

    def close(self):
        self._conn.close()


# ─── CLI ─────────────────────────────────────────────────────────────────────


def _cli_main():
    """Minimal CLI entry point."""
    import sys

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("chain-probe: Step-level semantic fault isolation for LLM pipelines")
        print()
        print("Usage:")
        print("  chain-probe history <pipeline_name>  — Show recent cascade runs")
        print("  chain-probe show <run_id>             — Show details of a run")
        print("  chain-probe version                   — Show version")
        print()
        print("Python API:")
        print("  from chain_probe import Pipeline, run_cascade")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "version":
        print(f"chain-probe {__version__}")
        sys.exit(0)

    if cmd == "history":
        if len(sys.argv) < 3:
            print("Usage: chain-probe history <pipeline_name>")
            sys.exit(1)
        store = ProbeStore()
        history = store.get_history(sys.argv[2])
        if not history:
            print("No runs found.")
        else:
            for h in history:
                status = "✓" if h["verdict"] == "healthy" else "✗"
                root = f" root_cause={h['root_cause']}" if h["root_cause"] else ""
                print(f"  {status} #{h['id']} {h['verdict']} "
                      f"({h['failed_steps']}/{h['total_steps']} failed){root} "
                      f"@ {h['created_at']}")
        store.close()
        sys.exit(0)

    if cmd == "show":
        if len(sys.argv) < 3:
            print("Usage: chain-probe show <run_id>")
            sys.exit(1)
        store = ProbeStore()
        run = store.get_run(int(sys.argv[2]))
        if not run:
            print(f"Run #{sys.argv[2]} not found.")
        else:
            print(json.dumps(run, indent=2))
        store.close()
        sys.exit(0)

    print(f"Unknown command: {cmd}")
    sys.exit(1)
