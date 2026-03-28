"""Tests for chain-probe: step-level semantic fault isolation."""

import json
import tempfile
from pathlib import Path

import pytest

from chain_probe import (
    CascadeResult,
    FaultType,
    Pipeline,
    PipelineVerdict,
    ProbeStore,
    StepInput,
    StepOutput,
    StepRecord,
    StepVerdict,
    create_pipeline,
    run_cascade,
    __version__,
)


# ─── Model Tests ─────────────────────────────────────────────────────────────


class TestStepInput:
    def test_fingerprint_auto_generated(self):
        si = StepInput(args=("hello",))
        assert len(si.fingerprint) == 16

    def test_same_args_same_fingerprint(self):
        a = StepInput(args=("hello",), kwargs={"k": 1})
        b = StepInput(args=("hello",), kwargs={"k": 1})
        assert a.fingerprint == b.fingerprint

    def test_different_args_different_fingerprint(self):
        a = StepInput(args=("hello",))
        b = StepInput(args=("world",))
        assert a.fingerprint != b.fingerprint

    def test_custom_fingerprint_preserved(self):
        si = StepInput(args=("hello",), fingerprint="custom123")
        assert si.fingerprint == "custom123"


class TestStepOutput:
    def test_fingerprint_auto_generated(self):
        so = StepOutput(value="result")
        assert len(so.fingerprint) == 16

    def test_none_value_no_fingerprint(self):
        so = StepOutput(value=None)
        assert so.fingerprint == ""

    def test_error_stored(self):
        so = StepOutput(error="something broke")
        assert so.error == "something broke"


class TestStepRecord:
    def test_to_dict(self):
        record = StepRecord(
            step_name="extract",
            step_index=0,
            input=StepInput(args=("x",)),
            output=StepOutput(value="y"),
            duration_ms=10.5,
            verdict=StepVerdict.PASS,
            fault_type=FaultType.UNCLEAR,
        )
        d = record.to_dict()
        assert d["step_name"] == "extract"
        assert d["step_index"] == 0
        assert d["verdict"] == "pass"
        assert d["duration_ms"] == 10.5


class TestCascadeResult:
    def test_healthy_pipeline(self):
        result = CascadeResult(
            pipeline_name="test",
            pipeline_verdict=PipelineVerdict.HEALTHY,
        )
        assert result.passed is True
        assert result.failed_steps == []

    def test_failed_pipeline(self):
        records = [
            StepRecord("a", 0, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("b", 1, StepInput(), StepOutput(error="fail"),
                        verdict=StepVerdict.FAIL, fault_type=FaultType.ROOT_CAUSE),
        ]
        result = CascadeResult(
            pipeline_name="test",
            steps=records,
            pipeline_verdict=PipelineVerdict.FAILED,
            root_cause_step="b",
            root_cause_index=1,
        )
        assert result.passed is False
        assert len(result.failed_steps) == 1
        assert result.root_cause.step_name == "b"

    def test_to_json(self):
        result = CascadeResult(pipeline_name="test")
        j = result.to_json()
        parsed = json.loads(j)
        assert parsed["pipeline_name"] == "test"

    def test_to_dict_roundtrip(self):
        result = CascadeResult(
            pipeline_name="test",
            pipeline_verdict=PipelineVerdict.FAILED,
            root_cause_step="step_1",
            root_cause_index=1,
        )
        d = result.to_dict()
        assert d["pipeline_verdict"] == "failed"
        assert d["root_cause_step"] == "step_1"

    def test_summary(self):
        records = [
            StepRecord("extract", 0, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("transform", 1, StepInput(), StepOutput(error="boom"),
                        verdict=StepVerdict.FAIL, fault_type=FaultType.ROOT_CAUSE),
        ]
        result = CascadeResult(
            pipeline_name="test",
            steps=records,
            pipeline_verdict=PipelineVerdict.FAILED,
            root_cause_step="transform",
            root_cause_index=1,
        )
        s = result.summary()
        assert "transform" in s
        assert "FAILED" in s


# ─── Pipeline Tests ──────────────────────────────────────────────────────────


class TestPipeline:
    def test_create_empty_pipeline(self):
        p = Pipeline("test")
        assert p.step_count == 0
        assert p.step_names == []

    def test_probe_decorator_registers_step(self):
        p = Pipeline("test")

        @p.probe()
        def step_a(x):
            return x + 1

        assert p.step_count == 1
        assert p.step_names == ["step_a"]

    def test_probe_custom_name(self):
        p = Pipeline("test")

        @p.probe(name="custom_name")
        def step_a(x):
            return x + 1

        assert p.step_names == ["custom_name"]

    def test_add_step_imperative(self):
        p = Pipeline("test")
        p.add_step(lambda x: x * 2, name="doubler")
        assert p.step_count == 1
        assert p.step_names == ["doubler"]

    def test_cascade_all_pass(self):
        p = Pipeline("happy_path")

        @p.probe()
        def add_one(x):
            return x + 1

        @p.probe()
        def double(x):
            return x * 2

        @p.probe()
        def to_string(x):
            return str(x)

        result = p.cascade(initial_input=5)
        assert result.pipeline_verdict == PipelineVerdict.HEALTHY
        assert result.passed is True
        assert len(result.steps) == 3
        assert result.steps[0].output.value == 6
        assert result.steps[1].output.value == 12
        assert result.steps[2].output.value == "12"
        assert result.root_cause is None

    def test_cascade_step_exception(self):
        p = Pipeline("error_path")

        @p.probe()
        def good_step(x):
            return x + 1

        @p.probe()
        def bad_step(x):
            raise ValueError("step 2 broke")

        @p.probe()
        def after_step(x):
            return x

        result = p.cascade(initial_input=5)
        assert result.pipeline_verdict == PipelineVerdict.FAILED
        assert result.root_cause_step == "bad_step"
        assert result.root_cause_index == 1
        assert result.steps[1].output.error == "step 2 broke"
        assert result.steps[1].fault_type == FaultType.ROOT_CAUSE
        # Step 3 should be classified as INHERITED
        assert result.steps[2].fault_type in (FaultType.INHERITED, FaultType.UNCLEAR)

    def test_cascade_first_step_fails(self):
        p = Pipeline("first_fails")

        @p.probe()
        def bad_first(x):
            raise RuntimeError("first step dead")

        @p.probe()
        def second(x):
            return x

        result = p.cascade(initial_input="hello")
        assert result.pipeline_verdict == PipelineVerdict.FAILED
        assert result.root_cause_index == 0
        assert result.steps[0].fault_type == FaultType.ROOT_CAUSE

    def test_cascade_with_validator_pass(self):
        p = Pipeline("validated")

        def check_positive(inp, out):
            if out > 0:
                return 1.0, "positive"
            return 0.0, "not positive"

        @p.probe(validator=check_positive)
        def add_ten(x):
            return x + 10

        result = p.cascade(initial_input=5)
        assert result.pipeline_verdict == PipelineVerdict.HEALTHY
        assert result.steps[0].validator_score == 1.0

    def test_cascade_with_validator_fail(self):
        p = Pipeline("validated_fail")

        def check_positive(inp, out):
            if out > 0:
                return 1.0, "positive"
            return 0.0, "not positive"

        @p.probe(validator=check_positive, threshold=0.5)
        def make_negative(x):
            return -1

        result = p.cascade(initial_input=5)
        assert result.pipeline_verdict == PipelineVerdict.FAILED
        assert result.steps[0].verdict == StepVerdict.FAIL
        assert result.steps[0].validator_score == 0.0

    def test_cascade_with_numeric_validator(self):
        p = Pipeline("numeric_val")

        @p.probe(validator=lambda inp, out: 0.8)
        def step(x):
            return x

        result = p.cascade(initial_input=1)
        assert result.steps[0].validator_score == 0.8
        assert result.steps[0].verdict == StepVerdict.PASS

    def test_cascade_validator_error(self):
        p = Pipeline("val_error")

        def bad_validator(inp, out):
            raise Exception("validator crashed")

        @p.probe(validator=bad_validator)
        def step(x):
            return x

        result = p.cascade(initial_input=1)
        assert result.steps[0].verdict == StepVerdict.DEGRADED
        assert "Validator error" in result.steps[0].validator_reason

    def test_cascade_degraded_verdict(self):
        p = Pipeline("degraded")

        def barely_pass(inp, out):
            return 0.55, "barely"

        @p.probe(validator=barely_pass, threshold=0.5)
        def step(x):
            return x

        result = p.cascade(initial_input=1)
        # 0.55 >= 0.5 threshold, but < 0.7 (threshold + 0.2) → DEGRADED
        assert result.steps[0].verdict == StepVerdict.DEGRADED
        assert result.pipeline_verdict == PipelineVerdict.DEGRADED

    def test_cascade_empty_pipeline(self):
        p = Pipeline("empty")
        result = p.cascade(initial_input=1)
        assert result.pipeline_verdict == PipelineVerdict.HEALTHY
        assert len(result.steps) == 0

    def test_cascade_single_step(self):
        p = Pipeline("single")

        @p.probe()
        def only_step(x):
            return x * 2

        result = p.cascade(initial_input=3)
        assert result.passed is True
        assert result.steps[0].output.value == 6

    def test_cascade_records_duration(self):
        p = Pipeline("timed")

        @p.probe()
        def slow_step(x):
            return x

        result = p.cascade(initial_input=1)
        assert result.steps[0].duration_ms >= 0
        assert result.analysis_duration_ms >= 0

    def test_multi_step_inherited_fault(self):
        """Step 2 fails, step 3 and 4 should be INHERITED."""
        p = Pipeline("multi_inherit")

        @p.probe()
        def step1(x):
            return x + 1

        @p.probe()
        def step2(x):
            raise ValueError("root cause here")

        @p.probe()
        def step3(x):
            if x is None:
                raise ValueError("got None from upstream")
            return x

        @p.probe()
        def step4(x):
            if x is None:
                raise ValueError("also got None")
            return x

        result = p.cascade(initial_input=5)
        assert result.root_cause_step == "step2"
        assert result.steps[1].fault_type == FaultType.ROOT_CAUSE
        assert result.steps[2].fault_type == FaultType.INHERITED
        assert result.steps[3].fault_type == FaultType.INHERITED


# ─── Convenience Function Tests ──────────────────────────────────────────────


class TestRunCascade:
    def test_basic_run(self):
        result = run_cascade(
            steps=[lambda x: x + 1, lambda x: x * 2, lambda x: str(x)],
            initial_input=5,
            pipeline_name="convenience",
        )
        assert result.passed is True
        assert result.steps[2].output.value == "12"

    def test_with_validator(self):
        def check(inp, out):
            return (1.0, "ok") if out > 0 else (0.0, "bad")

        result = run_cascade(
            steps=[lambda x: x + 1],
            initial_input=5,
            validators={0: check},
        )
        assert result.steps[0].validator_score == 1.0

    def test_failure_detection(self):
        def fail_step(x):
            raise RuntimeError("boom")

        result = run_cascade(
            steps=[lambda x: x, fail_step, lambda x: x],
            initial_input=1,
        )
        assert result.pipeline_verdict == PipelineVerdict.FAILED
        assert result.root_cause_index == 1


# ─── CASCADE Analysis Tests ──────────────────────────────────────────────────


class TestCascadeAnalysis:
    def test_no_failures(self):
        records = [
            StepRecord("a", 0, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("b", 1, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
        ]
        from chain_probe import _cascade_analyze
        analyzed = _cascade_analyze(records)
        assert all(r.fault_type == FaultType.UNCLEAR for r in analyzed)

    def test_single_failure_is_root_cause(self):
        records = [
            StepRecord("a", 0, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("b", 1, StepInput(), StepOutput(error="fail"),
                        verdict=StepVerdict.FAIL),
        ]
        from chain_probe import _cascade_analyze
        analyzed = _cascade_analyze(records)
        assert analyzed[0].fault_type == FaultType.UNCLEAR
        assert analyzed[1].fault_type == FaultType.ROOT_CAUSE

    def test_cascading_failures(self):
        records = [
            StepRecord("a", 0, StepInput(), StepOutput(error="root"),
                        verdict=StepVerdict.FAIL),
            StepRecord("b", 1, StepInput(), StepOutput(error="inherited"),
                        verdict=StepVerdict.FAIL),
            StepRecord("c", 2, StepInput(), StepOutput(error="also inherited"),
                        verdict=StepVerdict.FAIL),
        ]
        from chain_probe import _cascade_analyze
        analyzed = _cascade_analyze(records)
        assert analyzed[0].fault_type == FaultType.ROOT_CAUSE
        assert analyzed[1].fault_type == FaultType.INHERITED
        assert analyzed[2].fault_type == FaultType.INHERITED

    def test_empty_records(self):
        from chain_probe import _cascade_analyze
        assert _cascade_analyze([]) == []

    def test_pass_then_independent_failure(self):
        records = [
            StepRecord("a", 0, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("b", 1, StepInput(), StepOutput(error="fail"),
                        verdict=StepVerdict.FAIL),
            StepRecord("c", 2, StepInput(), StepOutput(value="ok"),
                        verdict=StepVerdict.PASS),
            StepRecord("d", 3, StepInput(), StepOutput(error="independent"),
                        verdict=StepVerdict.FAIL),
        ]
        from chain_probe import _cascade_analyze
        analyzed = _cascade_analyze(records)
        assert analyzed[1].fault_type == FaultType.ROOT_CAUSE
        # d at index 3: prev step (c at index 2) passed, so d is INDEPENDENT
        assert analyzed[3].fault_type == FaultType.INDEPENDENT


# ─── Store Tests ─────────────────────────────────────────────────────────────


class TestProbeStore:
    def test_save_and_retrieve(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProbeStore(db)

        result = CascadeResult(
            pipeline_name="test_pipe",
            pipeline_verdict=PipelineVerdict.HEALTHY,
        )
        run_id = store.save(result)
        assert run_id >= 1

        history = store.get_history("test_pipe")
        assert len(history) == 1
        assert history[0]["verdict"] == "healthy"
        store.close()

    def test_get_run_details(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProbeStore(db)

        result = CascadeResult(
            pipeline_name="detail_test",
            pipeline_verdict=PipelineVerdict.FAILED,
            root_cause_step="step_b",
        )
        run_id = store.save(result)

        details = store.get_run(run_id)
        assert details["pipeline_name"] == "detail_test"
        assert details["root_cause_step"] == "step_b"
        store.close()

    def test_get_nonexistent_run(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProbeStore(db)
        assert store.get_run(999) is None
        store.close()

    def test_history_limit(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProbeStore(db)

        for i in range(5):
            store.save(CascadeResult(
                pipeline_name="limited",
                pipeline_verdict=PipelineVerdict.HEALTHY,
            ))

        history = store.get_history("limited", limit=3)
        assert len(history) == 3
        store.close()

    def test_history_empty(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProbeStore(db)
        assert store.get_history("nonexistent") == []
        store.close()


# ─── Version Test ────────────────────────────────────────────────────────────


class TestVersion:
    def test_version(self):
        assert __version__ == "0.1.0"


# ─── Integration Tests ───────────────────────────────────────────────────────


class TestIntegration:
    def test_full_pipeline_with_store(self, tmp_path):
        """End-to-end: build pipeline, run cascade, save to store, retrieve."""
        p = Pipeline("e2e_test")

        @p.probe()
        def extract(text):
            return text.upper()

        @p.probe()
        def transform(text):
            return text.replace(" ", "_")

        @p.probe(validator=lambda inp, out: (1.0, "ok") if len(out) > 0 else (0.0, "empty"))
        def load(text):
            return f"[{text}]"

        result = p.cascade(initial_input="hello world")
        assert result.passed is True
        assert result.steps[2].output.value == "[HELLO_WORLD]"

        db = tmp_path / "e2e.db"
        store = ProbeStore(db)
        run_id = store.save(result)
        retrieved = store.get_run(run_id)
        assert retrieved["pipeline_verdict"] == "healthy"
        store.close()

    def test_real_world_llm_pipeline_simulation(self):
        """Simulates a 4-step LLM pipeline where step 2 produces bad output."""
        p = Pipeline("llm_pipeline")

        @p.probe()
        def retrieve_context(query):
            return {"query": query, "docs": ["doc1", "doc2"]}

        @p.probe(
            validator=lambda inp, out: (0.2, "hallucinated") if "HALLUCINATED" in str(out) else (0.9, "ok"),
            threshold=0.5,
        )
        def generate_answer(context):
            # Simulates a hallucination
            return {"answer": "HALLUCINATED: The sky is green", "sources": context["docs"]}

        @p.probe()
        def format_response(answer):
            return f"Answer: {answer['answer']}"

        @p.probe()
        def deliver(response):
            return {"status": "sent", "content": response}

        result = p.cascade(initial_input="What color is the sky?")
        assert result.pipeline_verdict == PipelineVerdict.FAILED
        assert result.root_cause_step == "generate_answer"
        assert result.root_cause_index == 1
        assert result.steps[1].validator_reason == "hallucinated"
        # Steps after the root cause that pass aren't marked as failed
        # but the pipeline still fails due to the root cause
