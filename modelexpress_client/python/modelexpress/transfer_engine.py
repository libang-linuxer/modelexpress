# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mooncake TransferEngine registration, scatter reads and source publication."""

from __future__ import annotations

import logging
import time
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

import torch

from . import p2p_pb2
from .adapter import StrategyRecoveryError
from .metadata import publish as publication
from .metadata.payload import tensor_source_metadata, worker_tensor_descriptors
from .metadata.publisher import PublisherThread

if TYPE_CHECKING:
    from .load_strategy.context import LoadContext

logger = logging.getLogger(__name__)
_BATCH_BYTES = 1024 * 1024 * 1024


class TransferEngineReceiveError(StrategyRecoveryError):
    """A read may still write to registered memory. Do not retry or release it."""


class TransferEngineSession:
    """Own a Mooncake endpoint and its registrations for one vLLM model."""

    def __init__(self):
        from mooncake.engine import TransferEngine

        host = publication._get_worker_host()
        self.engine = TransferEngine()
        if not callable(getattr(self.engine, "submit_scatter_read", None)):
            raise RuntimeError("TransferEngine requires Mooncake >=0.3.14 with submit_scatter_read")
        status = self.engine.initialize(host, "P2PHANDSHAKE", "rdma", "")
        if status != 0:
            raise RuntimeError(f"TransferEngine initialization failed: {status}")
        self.session_id = f"{host}:{self.engine.get_rpc_port()}"
        self.weight_info = {}
        self._registered: set[int] = set()

    def register(self, tensors: dict[str, torch.Tensor]) -> None:
        self.weight_info, self._registered = register_tensors(tensors, self.engine)

    def unregister(self) -> None:
        if not unregister(self._registered, self.engine):
            raise StrategyRecoveryError("Could not release TransferEngine registrations")
        self._registered.clear()
        self.weight_info = {}

    def receive(self, ctx: LoadContext, source_worker) -> None:
        if not self.weight_info:
            raise RuntimeError("TransferEngine target registration failed")
        try:
            receive(ctx.tensors, self.engine, source_worker, ctx)
        except TransferEngineReceiveError:
            # The pending read owns these registrations even during rollback.
            self._registered.clear()
            raise
        logger.info(
            "[Worker %s] TransferEngine transfer complete: role=%s source=%s",
            ctx.global_rank, ctx.p2p_role, source_worker.transfer_engine_session_id,
        )

    def publish(self, ctx: LoadContext) -> None:
        if self.weight_info:
            publish(
                ctx=ctx,
                session_id=self.session_id,
                weight_info=self.weight_info,
                ready_fn=ctx.source_ready_fn,
            )


def _iter_receive_batches(
    ranges: Iterable[tuple[int, int, int]], max_bytes: int
) -> Iterator[list[tuple[int, int, int]]]:
    batch = []
    used = 0
    for local, remote, remaining in ranges:
        while remaining:
            size = min(remaining, max_bytes - used)
            batch.append((local, remote, size))
            local += size
            remote += size
            remaining -= size
            used += size
            if used == max_bytes:
                yield batch
                batch = []
                used = 0
    if batch:
        yield batch


# Keep native operations and registered storage alive if a load is interrupted.
_pending_receives: dict[
    object, tuple[object | None, object, dict[str, torch.Tensor]]
] = {}


def _coalesce_cuda_memory_regions(
    regions: dict[int, int],
) -> list[tuple[int, int]]:
    """Merge occupied allocator blocks within a single CUDA allocation."""
    blocks: list[tuple[int, int, int]] = []
    try:
        for segment in torch.cuda.memory_snapshot():
            if segment.get("is_expandable", True):
                continue
            for block in segment["blocks"]:
                if block["state"] != "active_allocated":
                    continue
                block_start = block["address"]
                block_end = block_start + block["size"]
                blocks.append((block_start, block_end, segment["address"]))
    except (AttributeError, KeyError, TypeError, RuntimeError) as exc:
        logger.warning(
            "Cannot inspect CUDA allocations; registering individual tensors: %s", exc
        )
        return list(regions.items())

    blocks.sort()
    block_starts = [start for start, _, _ in blocks]
    merged: list[tuple[int, int, int | None]] = []
    for addr, size in sorted(regions.items()):
        start, end = addr, addr + size
        segment: int | None = None
        # Expand only when the block covers the entire tensor range.
        index = bisect_right(block_starts, addr) - 1
        if index >= 0 and end <= blocks[index][1]:
            start, end, segment = blocks[index]

        if merged:
            prev_start, prev_end, prev_segment = merged[-1]
            same_segment = segment is not None and segment == prev_segment
            if same_segment and start <= prev_end:
                merged[-1] = (prev_start, max(prev_end, end), segment)
                continue
            if start < prev_end:
                # An unrecognized range overlaps an expanded allocator block.
                return list(regions.items())
        merged.append((start, end, segment))

    return [(start, end - start) for start, end, _ in merged]


def receive(
    tensors: dict[str, torch.Tensor],
    transfer_engine,
    source_worker,
    ctx: LoadContext,
) -> None:
    ranges = _receive_ranges(tensors, source_worker)
    logger.info(
        "[Worker %s] Receiving %d tensors via TransferEngine",
        ctx.global_rank,
        len(ranges),
    )
    for batch in _iter_receive_batches(ranges, _BATCH_BYTES):
        _receive_batch(
            batch,
            transfer_engine,
            session_id=source_worker.transfer_engine_session_id,
            tensors=tensors,
            global_rank=ctx.global_rank,
        )


def _receive_ranges(
    tensors: dict[str, torch.Tensor],
    source_worker,
) -> list[tuple[int, int, int]]:
    """Validate the full manifest before any receive is submitted."""
    seed_weight_info = {
        tensor.name: (tensor.addr, tensor.size)
        for tensor in worker_tensor_descriptors(source_worker)
    }

    source_only = sorted(set(seed_weight_info) - set(tensors))
    if source_only:
        raise RuntimeError(
            f"ModelExpress transfer_engine: {len(source_only)} source-only tensors "
            "(first five): "
            f"{source_only[:5]}"
        )

    ranges = []
    for name, tensor in tensors.items():
        weight_info = seed_weight_info.get(name)
        if weight_info is None:
            raise RuntimeError(
                f"ModelExpress transfer_engine: missing tensor {name!r} "
                "in source metadata"
            )
        seed_ptr, seed_size = weight_info
        local_size = tensor.numel() * tensor.element_size()
        if seed_size != local_size:
            raise RuntimeError(
                f"ModelExpress transfer_engine: size mismatch for {name}: "
                f"source={seed_size} bytes, local={local_size} bytes"
            )
        if local_size == 0:
            continue
        ranges.append((tensor.data_ptr(), seed_ptr, local_size))

    return ranges


def _receive_batch(
    batch: list[tuple[int, int, int]],
    transfer_engine,
    *,
    session_id: str,
    tensors: dict[str, torch.Tensor],
    global_rank: int,
) -> None:
    local_ptrs, remote_ptrs, lengths = map(list, zip(*batch))
    owner = object()
    _pending_receives[owner] = (None, transfer_engine, tensors)
    try:
        ticket = transfer_engine.submit_scatter_read(
            session_id,
            local_ptrs,
            lengths,
            remote_ptrs,
            lengths,
            [[0] for _ in lengths],
            [[0] for _ in lengths],
            [[size] for size in lengths],
        )
        _pending_receives[owner] = (
            ticket, transfer_engine, tensors
        )
        _drain_ticket(ticket, global_rank, sum(lengths))
    except Exception as exc:
        raise TransferEngineReceiveError(
            "ModelExpress transfer_engine: receive raised with unknown "
            "completion; operation and buffers retained"
        ) from exc
    del _pending_receives[owner]
    if ticket.status.name != "COMPLETED":
        raise RuntimeError(
            "ModelExpress transfer_engine: receive failed after draining "
            f"with status={ticket.status}"
        )


def _drain_ticket(
    ticket, global_rank: int, batch_bytes: int
) -> None:
    """Wait for physical completion, warning every 30 seconds while pending."""
    started = time.monotonic()
    next_warning = started + 30
    while not ticket.drained:
        ticket.drain(1000)
        if ticket.drained:
            break
        now = time.monotonic()
        if now >= next_warning:
            logger.warning(
                "[Worker %s] TransferEngine receive still pending after "
                "%.1fs (batch_bytes=%d); "
                "retaining registered buffers while draining",
                global_rank,
                now - started,
                batch_bytes,
            )
            next_warning = now + 30


def register_tensors(
    tensors: dict[str, torch.Tensor],
    transfer_engine,
) -> tuple[dict[str, tuple[int, int, int]], set[int]]:
    """Register tensor storage and return transfer metadata and registered bases."""
    start = time.perf_counter()
    weight_info = {
        name: (tensor.data_ptr(), tensor.numel(), tensor.element_size())
        for name, tensor in tensors.items()
    }
    regions: dict[int, int] = {}
    for addr, numel, element_size in weight_info.values():
        size = numel * element_size
        if size:
            regions[addr] = max(regions.get(addr, 0), size)
    attempts: list[tuple[str, Iterable[tuple[int, int]]]] = []
    if regions and next(iter(tensors.values())).is_cuda:
        preferred_regions = _coalesce_cuda_memory_regions(regions)
        if len(preferred_regions) != len(regions) or any(
            regions.get(addr) != size for addr, size in preferred_regions
        ):
            attempts.append(("coalesced", preferred_regions))
    attempts.append(("original", regions.items()))

    for attempt, registration_regions in attempts:
        registered_ptrs = set()
        registered_bytes = 0
        try:
            for addr, size in registration_regions:
                ret = transfer_engine.register_memory(addr, size)
                if ret != 0:
                    raise RuntimeError(f"register_memory returned error={ret}")
                registered_ptrs.add(addr)
                registered_bytes += size
        except Exception as exc:
            rolled_back = unregister(
                registered_ptrs, transfer_engine
            )
            logger.warning(
                "TransferEngine registration failed (%s attempt, %s)",
                attempt,
                exc,
            )
            if not rolled_back or attempt == "original":
                raise
        else:
            break
    logger.info(
        "Registered %d TransferEngine regions for %d tensors (%d bytes) in %.3fs",
        len(registered_ptrs),
        len(tensors),
        registered_bytes,
        time.perf_counter() - start,
    )
    return weight_info, registered_ptrs


def unregister(
    registered_ptrs: set[int],
    transfer_engine,
) -> bool:
    """Try every registered base and report whether all were unregistered."""
    all_unregistered = True
    for addr in registered_ptrs:
        try:
            ret = transfer_engine.unregister_memory(addr)
            if ret != 0:
                all_unregistered = False
                logger.warning(
                    "ModelExpress transfer_engine: unregister_memory failed "
                    "for address %s, error=%s",
                    addr,
                    ret,
                )
        except Exception:
            all_unregistered = False
            logger.exception(
                "ModelExpress transfer_engine: unregister_memory raised "
                "for address %s",
                addr,
            )
    return all_unregistered


def publish(
    *,
    ctx: LoadContext,
    session_id: str,
    weight_info,
    ready_fn: Callable[[], bool] | None,
) -> bool:
    try:
        tensors = [
            p2p_pb2.TensorDescriptor(
                name=name,
                addr=addr,
                size=numel * element_size,
                device_id=ctx.device_id,
                dtype=str(ctx.tensors[name].dtype),
            )
            for name, (addr, numel, element_size) in weight_info.items()
        ]
        worker = p2p_pb2.WorkerMetadata(
            worker_rank=ctx.worker_rank,
            transfer_engine_session_id=session_id,
            tensor_source=tensor_source_metadata(tensors),
            accelerator=ctx.accelerator_backend.name,
        )
    except Exception:
        logger.exception(
            "[Worker %s] TransferEngine metadata payload build failed "
            "(worker_id=%s, worker_rank=%s)",
            ctx.global_rank,
            ctx.worker_id,
            ctx.worker_rank,
        )
        return False

    def publish_fn() -> str:
        mx_source_id = ctx.mx_client.publish_metadata(
            ctx.identity,
            worker,
            ctx.worker_id,
        )
        logger.info(
            "[Worker %s] Published TransferEngine metadata to MX server "
            "(mx_source_id=%s, worker_id=%s)",
            ctx.global_rank,
            mx_source_id,
            ctx.worker_id,
        )
        return mx_source_id

    try:
        heartbeat = PublisherThread(
            mx_client=ctx.mx_client,
            worker_id=ctx.worker_id,
            worker_rank=ctx.worker_rank,
            nixl_manager=None,
            publish_fn=publish_fn,
            ready_fn=ready_fn,
        )
        heartbeat.start()
        key = publication.publication_key(ctx.worker_rank, ctx.publication_namespace)
        publication._heartbeat_threads[key] = heartbeat
    except Exception:
        logger.exception(
            "[Worker %s] TransferEngine heartbeat startup failed "
            "(worker_id=%s, worker_rank=%s)",
            ctx.global_rank,
            ctx.worker_id,
            ctx.worker_rank,
        )
        return False
    logger.info(
        "[Worker %s] Scheduled TransferEngine source publication after "
        "engine readiness (worker_id=%s)",
        ctx.global_rank,
        ctx.worker_id,
    )
    return True
