# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch import nn

from modelexpress import p2p_pb2, transfer_engine as te
from modelexpress.engines.vllm import adapter, loader
from modelexpress.engines.vllm.source_identity import is_pinned_revision
from modelexpress.load_strategy import base, execute_load_strategies
from modelexpress.load_strategy.context import LoadResult
from modelexpress.load_strategy.default_strategy import DefaultStrategy
from modelexpress.load_strategy.instant_tensor_strategy import InstantTensorStrategy
from modelexpress.load_strategy.model_streamer_strategy import (
    ModelStreamerStrategy,
    _resolve_model_uri,
)
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
from modelexpress.metadata.source_id import compute_mx_source_id
from modelexpress.types import ManifestMismatchError


@pytest.fixture
def config(monkeypatch, mock_accelerator_backend_cls):
    for name in (
        "MX_MODEL_URI", "MX_DRAFT_MODEL_URI", "MX_MODEL_REVISION",
        "MX_DRAFT_MODEL_REVISION", "MX_MODEL_NAME_OVERRIDE", "MX_DISABLE_DRAFT_P2P",
        "MX_ARTIFACT_READY_URL", "MX_P2P_COLD_START",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MX_SERVER_ADDRESS", "localhost:8001")
    monkeypatch.setenv("MX_METADATA_PORT", "5555")
    monkeypatch.setenv("MX_DRAFT_PORT_OFFSET", "10000")
    backend = mock_accelerator_backend_cls(torch_device_type="cpu")
    monkeypatch.setattr(adapter, "accelerator_backend_for", lambda device: backend)
    monkeypatch.setattr(adapter, "create_metadata_client", MagicMock())
    monkeypatch.setattr(loader, "_loader_registry", {})
    target = SimpleNamespace(
        model="org/model", model_weights=None, revision="rev", quantization=None,
        dtype=torch.float32, runner_type="generate",
    )
    draft = SimpleNamespace(**{**vars(target), "runner_type": "draft"})
    return SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            target_model_config=target, draft_model_config=draft, method="mtp",
        ),
        load_config=SimpleNamespace(device="cpu:0"),
        parallel_config=SimpleNamespace(rank=0, tensor_parallel_size=1, pipeline_parallel_size=1),
    )


@pytest.mark.parametrize("draft_first", [False, True])
def test_models_on_one_device_publish_and_wake_their_own_weights(config, draft_first):
    main, draft = (loader.MxModelLoader(config.load_config) for _ in range(2))
    loads = [(main, config.model_config), (draft, config.speculative_config.draft_model_config)]
    if draft_first:
        loads.reverse()

    def register_and_publish(model, ctx):
        base.register_tensors(model, ctx)
        base.publish_metadata(ctx)
        return model

    with (
        patch.object(loader, "initialize_model", side_effect=lambda **kw: nn.Linear(2, 2)),
        patch.object(loader, "run_load_strategy_chain", side_effect=register_and_publish),
        patch.object(loader, "install_vllm_cache_artifacts") as install,
        patch.object(loader, "schedule_vllm_cache_artifact_publish") as artifacts,
        patch.object(base, "is_nixl_available", return_value=True),
        patch.object(base, "_init_nixl_manager", side_effect=lambda *args: MagicMock(
            tensor_descriptors=[],
        )) as init,
        patch.object(base, "publish_metadata_and_ready") as publish,
    ):
        for model_loader, model_config in loads:
            model = model_loader.load_model(config, model_config)
            ctx = model_loader._ctx
            assert ctx.source_ready_fn is None
            assert set(ctx.tensors) == {"weight", "bias"}
            assert model.weight.data_ptr() == ctx.tensors["weight"].data_ptr()
            assert init.call_args.args[3] == 5555 + ctx.port_offset
            assert publish.call_args.args[5] == ctx.identity
            assert publish.call_args.kwargs["publication_namespace"] == ctx.publication_namespace
            assert publish.call_args.kwargs["port_offset"] == ctx.port_offset

    assert loader.get_model_loader(0) is main
    assert loader.get_model_loader(0, "draft") is draft
    assert main.tensors["weight"].data_ptr() != draft.tensors["weight"].data_ptr()
    assert main.nixl_manager is not draft.nixl_manager
    assert main._ctx.port_offset == 0 and draft._ctx.port_offset == 10000
    assert main._ctx.publication_namespace == ""
    assert draft._ctx.publication_namespace == "vllm-draft"
    assert compute_mx_source_id(main._ctx.identity) != compute_mx_source_id(draft._ctx.identity)
    assert not main._ctx.identity.extra_parameters
    assert draft._ctx.identity.extra_parameters["model_role"] == "draft"
    install.assert_called_once_with(main._ctx)
    artifacts.assert_called_once_with(main._ctx)
    clients = adapter.create_metadata_client.call_args_list
    assert {c.kwargs["port_offset"] for c in clients} == {0, 10000}

    managers = main.nixl_manager, draft.nixl_manager
    with (
        patch.object(loader, "unpublish_metadata") as withdraw,
        patch.object(loader, "register_tensors") as register,
        patch.object(loader, "publish_metadata") as publish,
    ):
        main.on_sleep(1)
        assert withdraw.call_args_list == [call(main._ctx), call(draft._ctx)]
        for manager in managers:
            manager.shutdown.assert_called_once()
        main.on_wake_up(["kv_cache"])
        publish.assert_not_called()
        main.on_wake_up(["weights"])
        assert publish.call_args_list == [call(main._ctx), call(draft._ctx)]
        assert register.call_count == 2
        draft.on_sleep(2)
        draft.on_wake_up(None)
        assert withdraw.call_args.args == (draft._ctx,)
        assert publish.call_count == 2


@pytest.mark.parametrize(
    "path,weights,revision,draft_uri,expected_uri,expected_revision",
    [
        ("/cache/main", None, "rev", None, "s3://main", "main-pin"),
        ("/cache/main", "s3://main", "rev", None, "s3://main", "main-pin"),
        ("/cache/main", None, "rev", "s3://other", "s3://other", "rev"),
        ("/cache/main", None, "other-rev", None, "/cache/main", "other-rev"),
        ("/cache/main", "/other/weights", "rev", None, "/other/weights", "rev"),
        ("org/draft", None, "rev", None, "org/draft", "rev"),
    ],
)
def test_draft_resolves_storage_and_revision_without_a_main_loader(
    config, monkeypatch, path, weights, revision, draft_uri, expected_uri, expected_revision,
):
    monkeypatch.setenv("MX_MODEL_URI", "s3://main")
    monkeypatch.setenv("MX_MODEL_REVISION", "main-pin")
    monkeypatch.setenv("MX_MODEL_NAME_OVERRIDE", "main-alias")
    if draft_uri:
        monkeypatch.setenv("MX_DRAFT_MODEL_URI", draft_uri)
    config.model_config.model = "/cache/main"
    config.model_config.model_weights = "s3://main"
    draft = config.speculative_config.draft_model_config
    draft.model, draft.model_weights, draft.revision = path, weights, revision
    ctx = adapter.build_vllm_load_context(config, draft)
    assert _resolve_model_uri(ctx) == expected_uri
    assert ctx.identity.revision == expected_revision
    assert (ctx.identity.model_name == "main-alias") == (expected_revision == "main-pin")
    assert is_pinned_revision(config, draft) == (expected_revision == "main-pin")

    monkeypatch.setenv("MX_DRAFT_MODEL_REVISION", "draft-pin")
    assert ctx.adapter.build_identity().revision == "draft-pin"
    assert is_pinned_revision(config, draft)


def test_draft_identity_uses_effective_uri_and_draft_parallelism(config, monkeypatch):
    spec = config.speculative_config
    spec.method = "draft_model"
    spec.draft_parallel_config = SimpleNamespace(tensor_parallel_size=2)
    draft = spec.draft_model_config
    # vLLM can also pass a draft-scoped VllmConfig into the loader.
    config.model_config = draft
    config.parallel_config = spec.draft_parallel_config
    monkeypatch.setenv("MX_MODEL_URI", "s3://shared")
    identity = adapter.build_vllm_load_context(config, draft).identity
    assert identity.tensor_parallel_size == 2
    assert identity.extra_parameters["draft_weights"] == "s3://shared"
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://shared")
    assert adapter.build_vllm_load_context(config, draft).identity == identity
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://different")
    assert adapter.build_vllm_load_context(config, draft).identity != identity


@pytest.mark.parametrize("cold_start", [False, True])
def test_mtp_identity_uses_the_loaded_expert_layout(config, monkeypatch, cold_start):
    monkeypatch.setenv("MX_P2P_COLD_START", "1" if cold_start else "0")
    spec = config.speculative_config
    spec.draft_parallel_config = SimpleNamespace(tensor_parallel_size=2)
    config.parallel_config.tensor_parallel_size = 2
    source_ids = set()
    for enable_ep, dp, expected_ep in [(False, 1, 1), (True, 1, 2), (True, 2, 4)]:
        config.parallel_config.enable_expert_parallel = enable_ep
        config.parallel_config.data_parallel_size = dp
        ctx = adapter.build_vllm_load_context(config, spec.draft_model_config)
        assert ctx.identity.expert_parallel_size == expected_ep
        if cold_start:
            assert ctx.identity.extra_parameters["vllm_data_parallel_size"] == str(dp)
        source_ids.add(compute_mx_source_id(ctx.identity))
    assert len(source_ids) == 3


def test_draft_peer_miss_loads_its_own_checkpoint(config, monkeypatch):
    monkeypatch.setenv("MX_MODEL_URI", "s3://target")
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://draft")
    ctx = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    ctx.accelerator_backend.rdma_p2p = True
    ctx.mx_client.list_sources.return_value.instances = []
    model = nn.Linear(1, 1, bias=False)
    model.load_weights = lambda weights: model.load_state_dict(dict(weights))
    saved = {"weight": torch.full_like(model.weight, 42)}
    with (
        patch("modelexpress.load_strategy.rdma_strategy.is_nixl_available", return_value=True),
        patch.object(ctx.adapter, "all_gather_state", side_effect=lambda state: (state,)),
        patch.object(ModelStreamerStrategy, "supports_explicit_uri", return_value=True),
        patch.object(
            ctx.adapter, "build_model_streamer_weight_iter", return_value=saved.items()
        ) as read,
        patch.object(ctx.adapter, "after_weight_iter_load"),
        patch.object(base, "is_nixl_available", return_value=False),
    ):
        loaded = execute_load_strategies(model, ctx, [RdmaStrategy(), ModelStreamerStrategy()])
    assert ctx.mx_client.list_sources.call_args.kwargs["identity"] == ctx.identity
    read.assert_called_once_with("s3://draft", model=model)
    torch.testing.assert_close(loaded.weight, saved["weight"])


def test_fatal_draft_load_releases_cold_start_lease_and_preserves_main(config, monkeypatch):
    monkeypatch.setenv("MX_P2P_COLD_START", "1")
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "http://localhost/health")
    main, draft = (loader.MxModelLoader(config.load_config) for _ in range(2))
    manager, lease = MagicMock(), MagicMock()

    def load(model, ctx):
        assert ctx.source_ready_fn()
        if ctx.p2p_role == "draft":
            raise RuntimeError("draft failed")
        ctx.nixl_manager = manager
        ctx.donor_lease = lease
        return model

    with (
        patch("modelexpress.cold_start.coordinate") as elect,
        patch.object(loader, "_vllm_health_ready", return_value=True) as health,
        patch.object(loader, "initialize_model", side_effect=lambda **kw: nn.Linear(1, 1)),
        patch.object(loader, "install_vllm_cache_artifacts"),
        patch.object(loader, "schedule_vllm_cache_artifact_publish"),
        patch.object(loader, "run_load_strategy_chain", side_effect=load),
        patch.object(loader, "unpublish_metadata") as withdraw,
    ):
        main.load_model(config, config.model_config)
        with pytest.raises(RuntimeError, match="draft failed"):
            draft.load_model(config, config.speculative_config.draft_model_config)
    elect.assert_called_once_with(main._ctx, 1)
    assert [c.args[0].p2p_role for c in health.call_args_list] == ["main", "draft"]
    lease.stop.assert_called_once()
    withdraw.assert_not_called()
    manager.shutdown.assert_not_called()
    assert loader.get_model_loader(0) is main
    assert loader.get_model_loader(0, "draft") is None


def test_disabled_draft_uses_its_storage_and_leaves_main_enabled(config, monkeypatch):
    monkeypatch.setenv("MX_DISABLE_DRAFT_P2P", "1")
    monkeypatch.setenv("MX_DRAFT_MODEL_URI", "s3://draft")
    monkeypatch.setenv("MX_DRAFT_PORT_OFFSET", "0")
    main = adapter.build_vllm_load_context(config, config.model_config)
    draft = adapter.build_vllm_load_context(config, config.speculative_config.draft_model_config)
    assert main.p2p_enabled
    assert not RdmaStrategy().is_available(draft)
    assert draft.port_offset == 0
    assert not InstantTensorStrategy().is_available(draft)
    assert _resolve_model_uri(draft) == "s3://draft"


def test_separate_draft_discovers_its_own_embedding_and_head(config):
    config.speculative_config.method = "draft_model"
    draft = config.speculative_config.draft_model_config
    draft.model = "org/draft"
    ctx = adapter.build_vllm_load_context(config, draft)
    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(3, 2)
    model.lm_head = nn.Linear(2, 3, bias=False)
    assert set(ctx.adapter.discover_tensors(LoadResult(model, model))) == {
        "model.embed_tokens.weight", "lm_head.weight"
    }
    original_id = compute_mx_source_id(ctx.identity)
    config.speculative_config.method = "eagle"
    assert compute_mx_source_id(ctx.adapter.build_identity()) != original_id


@pytest.mark.parametrize("method", ["eagle", "eagle3"])
@pytest.mark.parametrize("own_embed", [False, True])
@pytest.mark.parametrize("own_head", [False, True])
def test_eagle_receive_restores_checkpoint_ownership(config, method, own_embed, own_head):
    spec = config.speculative_config
    spec.method = method
    draft = spec.draft_model_config
    draft.model = "org/draft"
    donor = adapter.build_vllm_load_context(config, draft)
    peer = adapter.build_vllm_load_context(config, draft)

    def make_result(embed, head):
        model = nn.Module()
        model.model = nn.Module()
        # vLLM allocates both modules even when the checkpoint omits them.
        model.model.embed_tokens = nn.Embedding(3, 2)
        model.lm_head = nn.Linear(2, 3, bias=False)
        model.has_own_embed_tokens = embed
        model.has_own_lm_head = head
        return LoadResult(model, model)

    source = make_result(own_embed, own_head)
    target = make_result(not own_embed, not own_head)
    source_tensors = donor.adapter.discover_tensors(source)
    target_tensors = peer.adapter.discover_tensors(target)
    assert source_tensors.keys() == target_tensors.keys()
    with torch.no_grad():
        for name, tensor in target_tensors.items():
            tensor.copy_(source_tensors[name])
    peer.adapter.after_rdma_receive(target)

    assert target.model.has_own_embed_tokens is own_embed
    assert target.model.has_own_lm_head is own_head
    assert set(target.model.state_dict()) == {"model.embed_tokens.weight", "lm_head.weight"}
    torch.testing.assert_close(target.model.state_dict(), source.model.state_dict())


def test_eagle_rejects_invalid_ownership_before_changing_the_model(config):
    spec = config.speculative_config
    spec.method = "eagle3"
    ctx = adapter.build_vllm_load_context(config, spec.draft_model_config)
    model = nn.Linear(2, 2)
    model.has_own_embed_tokens = False
    model.has_own_lm_head = False
    result = LoadResult(model, model)
    tensors = ctx.adapter.discover_tensors(result)
    tensors["_mx_eagle_ownership"].copy_(torch.tensor([1, 2], dtype=torch.uint8))
    with pytest.raises(ManifestMismatchError, match="ownership flags"):
        ctx.adapter.after_rdma_receive(result)
    assert model.has_own_embed_tokens is False
    assert model.has_own_lm_head is False


@pytest.fixture
def mooncake(monkeypatch):
    factory = MagicMock()
    engine = factory.return_value
    engine.initialize.return_value = 0
    engine.get_rpc_port.return_value = 1234
    engine.register_memory.return_value = 0
    engine.unregister_memory.return_value = 0
    monkeypatch.setitem(sys.modules, "mooncake.engine", SimpleNamespace(TransferEngine=factory))
    monkeypatch.setenv("MX_WORKER_HOST", "10.0.0.1")
    monkeypatch.setattr(te.publication, "_heartbeat_threads", {})
    monkeypatch.setattr(te.PublisherThread, "start", lambda self: None)
    return factory


def test_transfer_engine_draft_inherits_transport_but_owns_its_registration(config, mooncake):
    options = {"transport": "transfer_engine", "num_threads": 2}
    config.load_config.model_loader_extra_config = options
    main = loader.MxModelLoader(config.load_config)
    assert main.load_config.model_loader_extra_config == {"num_threads": 2}
    assert options["transport"] == "transfer_engine"
    draft = loader.MxModelLoader(SimpleNamespace())
    mooncake.return_value.get_rpc_port.side_effect = [1234, 1235]

    def load(model, ctx):
        base.register_tensors(model, ctx)
        base.publish_metadata(ctx)
        return model

    with (
        patch.object(loader, "initialize_model", side_effect=lambda **kw: nn.Linear(2, 2)),
        patch.object(loader, "run_load_strategy_chain", side_effect=load),
        patch.object(base, "is_nixl_available", side_effect=AssertionError),
    ):
        main.load_model(config, config.model_config)
        config.load_config.model_loader_extra_config = {}
        draft.load_model(config, config.speculative_config.draft_model_config)
        assert mooncake.call_count == 2
        assert set(te.publication._heartbeat_threads) == {0, (0, "vllm-draft")}
        for i, instance in enumerate((main, draft)):
            ctx = instance._ctx
            assert ctx.identity.extra_parameters["transport"] == "transfer_engine"
            assert ctx.checkpoint_identity == ctx.identity
            publisher = te.publication._heartbeat_threads[
                te.publication.publication_key(0, ctx.publication_namespace)
            ]
            publisher._tick()
            identity, worker, worker_id = ctx.mx_client.publish_metadata.call_args.args
            assert identity == ctx.identity and worker_id == ctx.worker_id
            assert worker.transfer_engine_session_id == f"10.0.0.1:{1234 + i}"
            assert {t.name for t in te.worker_tensor_descriptors(worker)} == {"weight", "bias"}
        main.on_sleep(1)
        assert not te.publication._heartbeat_threads
        assert mooncake.return_value.unregister_memory.call_count == 4
        main.on_wake_up(None)
        assert mooncake.return_value.register_memory.call_count == 8
        assert len(te.publication._heartbeat_threads) == 2


@pytest.mark.parametrize("outcome", ["success", "failed", "unknown", "mismatch"])
def test_transfer_engine_receive_respects_completion(config, mooncake, monkeypatch, outcome):
    ctx = adapter.build_vllm_load_context(config, config.model_config)
    ctx.transfer_engine = te.TransferEngineSession()
    ctx.accelerator_backend.rdma_p2p = True
    ctx.serve_p2p_source = False
    model = nn.Linear(2, 1, bias=False)
    source = torch.full_like(model.weight, 42)
    worker = p2p_pb2.WorkerMetadata(
        transfer_engine_session_id="10.0.0.2:3456",
        tensors=[p2p_pb2.TensorDescriptor(
            name="weight", addr=source.data_ptr(), size=source.numel() * source.element_size(),
            dtype="torch.int32" if outcome == "mismatch" else str(source.dtype),
        )],
        accelerator=ctx.accelerator_backend.name,
    )
    ctx.mx_client.get_metadata.return_value = SimpleNamespace(found=True, worker=worker)
    ref = p2p_pb2.SourceInstanceRef(worker_rank=0, worker_id="peer", mx_source_id="source")

    def read(session, local, sizes, remote, *_):
        assert session == worker.transfer_engine_session_id
        if outcome == "unknown":
            raise RuntimeError("submission interrupted")
        ctypes.memmove(local[0], remote[0], sizes[0])
        status = "COMPLETED" if outcome == "success" else "FAILED"
        return SimpleNamespace(drained=True, status=SimpleNamespace(name=status))

    mooncake.return_value.submit_scatter_read.side_effect = read
    monkeypatch.setattr(te, "_pending_receives", {})
    with (
        patch.object(RdmaStrategy, "_find_source_instances", return_value=[ref]),
        patch.object(ctx.adapter, "all_gather_state", side_effect=lambda state: (state,)),
        patch.object(ctx.adapter, "prepare_rdma_target", side_effect=lambda r: r),
        patch.object(ctx.adapter, "before_rdma_receive", side_effect=lambda r: r),
        patch.object(ctx.adapter, "after_rdma_receive", side_effect=lambda r: r) as finalize,
        patch.object(ctx.adapter, "reinit_for_retry", side_effect=lambda r: r) as reset,
        patch.object(ctx.adapter, "load_via_native", side_effect=lambda r: r) as native,
        patch.object(ctx.adapter, "after_native_load"),
    ):
        strategies = [RdmaStrategy(), DefaultStrategy()]
        if outcome == "unknown":
            with pytest.raises(te.TransferEngineReceiveError):
                execute_load_strategies(model, ctx, strategies)
            assert te._pending_receives
            native.assert_not_called()
            reset.assert_not_called()
            mooncake.return_value.unregister_memory.assert_not_called()
            return
        loaded = execute_load_strategies(model, ctx, strategies)
    if outcome == "mismatch":
        mooncake.return_value.submit_scatter_read.assert_not_called()
    else:
        mooncake.return_value.submit_scatter_read.assert_called_once()
    if outcome == "success":
        torch.testing.assert_close(loaded.weight, source)
        native.assert_not_called()
        finalize.assert_called_once()
    else:
        reset.assert_called_once()
        native.assert_called_once()
        mooncake.return_value.unregister_memory.assert_called_once()


def test_unknown_weight_transport_rejected(config):
    config.load_config.model_loader_extra_config = {"transport": "typo"}
    with pytest.raises(ValueError, match="transport"):
        loader.MxModelLoader(config.load_config)
