# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Telemetry setup against the installed nemo-lens."""

import importlib
from types import SimpleNamespace

import pytest

from megatron.core.telemetry import span_groups
from megatron.training import global_vars, training

lens = pytest.importorskip("nemo.lens")
from nemo.lens.state import enabled_span_groups, set_enabled_span_groups  # noqa: E402


@pytest.fixture
def runtime(monkeypatch):
    """The runtime services without the ones that need a full config or process groups."""
    for name in ("MEGATRON_OTEL_ENABLED", "NEMO_LENS_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    logger = SimpleNamespace(otel_enabled=False, otel_service_name=None, otel_span_groups=None)
    cfg = SimpleNamespace(
        logger=logger,
        tokenizer=SimpleNamespace(padded_vocab_size=None),
        dist=SimpleNamespace(disable_jit_fuser=False),
    )
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)
    monkeypatch.setattr(global_vars, "_GLOBAL_TELEMETRY_HANDLE", None)
    for name in ("_bind_dataset_tokenizer", "_set_wandb_writer"):
        monkeypatch.setattr(global_vars, name, lambda *_: None)
    yield
    set_enabled_span_groups(frozenset())


def test_telemetry_off_still_builds_a_handle(runtime):
    # Catches: a call that the pinned nemo-lens rejects. It fails every run, telemetry on or off.
    global_vars.initialize_runtime_services(build_tokenizer=False)

    assert global_vars.get_telemetry().is_exporting is False
    assert not training._otel_telemetry_active()


@pytest.mark.parametrize("env", ["HOST_OTEL_ENABLED", "NEMO_LENS_ENABLED"])
def test_a_workload_that_owns_telemetry_keeps_it(runtime, monkeypatch, env):
    # Catches: Megatron's setup clears the span groups of a workload that enabled telemetry under
    # its own prefix, and fails at startup when the workload used the shared NEMO_LENS prefix.
    monkeypatch.setenv(env, "1")
    config = lens.NemoLensConfig.from_env(prefix="HOST_OTEL", fallback_prefix="NEMO_LENS")
    config.exporter = "console"
    config.span_groups = "job,microbatch"
    host = lens.setup_telemetry(config, _allow_reinit=True)

    global_vars.initialize_runtime_services(build_tokenizer=False, setup_telemetry=False)

    assert host.is_exporting
    assert global_vars.get_telemetry() is None  # Megatron must not shut the workload's down.
    assert enabled_span_groups() == {"job", "microbatch"}
    # Megatron's own span sites need a tracer although it holds no handle.
    training._otel_get_tracer().start_span("megatron.checkpoint.exposed_save").end()
    # Catches: no exit hooks, so a crash or SIGTERM loses the job spans that Megatron opened.
    assert training._otel_telemetry_active()
    set_enabled_span_groups(frozenset({"microbatch"}))
    assert not training._otel_telemetry_active()


@pytest.mark.parametrize(
    "env, ranks",
    [
        ({}, [3]),
        ({"MEGATRON_OTEL_EXPORT_RANK": "1"}, [1]),
        ({"MEGATRON_OTEL_RANK_STRATEGY": "all_ranks"}, [0, 1, 2, 3]),
        ({"NEMO_LENS_RANK_STRATEGY": "all_ranks"}, [0, 1, 2, 3]),
        ({"MEGATRON_OTEL_RANK_STRATEGY": "", "MEGATRON_OTEL_EXPORT_RANK": ""}, [3]),
    ],
)
def test_only_the_configured_ranks_export(monkeypatch, env, ranks):
    # Catches: every rank of a job exporting, since nemo-lens leaves the choice to its caller.
    for name in ("RANK_STRATEGY", "EXPORT_RANK"):
        monkeypatch.delenv(f"MEGATRON_OTEL_{name}", raising=False)
        monkeypatch.delenv(f"NEMO_LENS_{name}", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert [rank for rank in range(4) if global_vars._exports_telemetry(rank, 4)] == ranks


def test_a_quiet_rank_builds_a_handle_that_does_not_export(runtime, monkeypatch):
    # Catches: the rank choice computed but not applied to the nemo-lens config.
    monkeypatch.setenv("MEGATRON_OTEL_ENABLED", "1")
    monkeypatch.delenv("MEGATRON_OTEL_RANK_STRATEGY", raising=False)
    monkeypatch.setenv("MEGATRON_OTEL_EXPORT_RANK", "1")
    monkeypatch.setattr(global_vars, "safe_get_rank", lambda: 0)
    monkeypatch.setattr(global_vars, "safe_get_world_size", lambda: 2)

    global_vars._set_telemetry(None)

    assert global_vars.get_telemetry().is_exporting is False


def test_an_old_nemo_lens_fails_only_an_enabled_run(runtime, monkeypatch):
    # Catches: an import error that stops every run, telemetry on or off.
    monkeypatch.delattr(lens, "SpanRegistry")
    monkeypatch.delattr("nemo.lens.semconv.NV_DL_RANK")
    importlib.reload(span_groups)
    try:
        global_vars._set_telemetry(None)
        monkeypatch.setenv("MEGATRON_OTEL_ENABLED", "1")
        with pytest.raises(RuntimeError, match="SpanRegistry"):
            global_vars._set_telemetry(None)
    finally:
        monkeypatch.undo()
        importlib.reload(span_groups)
