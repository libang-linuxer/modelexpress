# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mooncake memory registration and batched weight reads."""

from __future__ import annotations

import logging
import os
import time
from bisect import bisect_right
from collections.abc import Iterable, Iterator

import torch

from .adapter import StrategyRecoveryError
from .metadata.payload import worker_tensor_descriptors
from .metadata.publish import _get_worker_host

logger = logging.getLogger(__name__)
_TRANSFER_ENGINE_BATCH_BYTES = 1024 * 1024 * 1024
# Keep native operations and registered storage alive if a load is interrupted.
_pending_transfer_engine_receives: dict[
    object, tuple[object | None, object, dict[str, torch.Tensor]]
] = {}


class TransferEngineReceiveError(StrategyRecoveryError):
    """A submitted read may still be writing to its registered destination."""


class TransferEngineSession:
    """Own one worker's Mooncake engine and its registered weight storage."""

    def __init__(self):
        try:
            from mooncake.engine import TransferEngine
        except ImportError as exc:
            raise ImportError(
                "vLLM transfer_engine weights require the Mooncake TransferEngine "
                "package for this CUDA version"
            ) from exc

        self.engine = TransferEngine()
        if not callable(getattr(self.engine, "submit_scatter_read", None)):
            raise RuntimeError(
                "vLLM transfer_engine requires Mooncake >=0.3.14 with submit_scatter_read"
            )
        host = _get_worker_host()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        protocol = os.environ.get("MOONCAKE_PROTOCOL", "rdma")
        ret = self.engine.initialize(host, "P2PHANDSHAKE", protocol, "")
        if ret != 0:
            raise RuntimeError(
                f"Mooncake initialization failed on {host} ({protocol}, error={ret})"
            )
        self.session_id = f"{host}:{self.engine.get_rpc_port()}"
        self.registered_ptrs: set[int] = set()
        logger.info("Mooncake weight session %s initialized (%s)", self.session_id, protocol)

    def register(self, tensors: dict[str, torch.Tensor]) -> None:
        register_tensors(tensors, self.engine, registered_ptrs=self.registered_ptrs)

    def unregister(self) -> None:
        if any(
            engine is self.engine
            for _, engine, _ in _pending_transfer_engine_receives.values()
        ):
            raise TransferEngineReceiveError(
                "Mooncake read has unknown completion; registered buffers retained"
            )
        if not unregister_memory(self.registered_ptrs, self.engine):
            raise StrategyRecoveryError("Could not unregister Mooncake weight storage")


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


def receive_tensors(
    tensors: dict[str, torch.Tensor],
    transfer_engine,
    source_worker,
    global_rank: int,
) -> None:
    ranges = _receive_ranges(tensors, source_worker)
    logger.info(
        "[Worker %s] Receiving %d tensors via TransferEngine from %s",
        global_rank,
        len(ranges),
        source_worker.transfer_engine_session_id,
    )
    for batch in _iter_receive_batches(ranges, _TRANSFER_ENGINE_BATCH_BYTES):
        _receive_batch(
            batch,
            transfer_engine,
            session_id=source_worker.transfer_engine_session_id,
            tensors=tensors,
            global_rank=global_rank,
        )
    logger.info(
        "[Worker %s] TransferEngine read complete from %s (%d bytes)",
        global_rank,
        source_worker.transfer_engine_session_id,
        sum(size for _, _, size in ranges),
    )


def _receive_ranges(
    tensors: dict[str, torch.Tensor],
    source_worker,
) -> list[tuple[int, int, int]]:
    """Validate the full manifest before any receive is submitted."""
    seed_weight_info = {t.name: t for t in worker_tensor_descriptors(source_worker)}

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
        local_size = tensor.numel() * tensor.element_size()
        if weight_info.size != local_size:
            raise RuntimeError(
                f"ModelExpress transfer_engine: size mismatch for {name}: "
                f"source={weight_info.size} bytes, local={local_size} bytes"
            )
        if weight_info.dtype:
            source_dtype = weight_info.dtype.removeprefix("torch.")
            if source_dtype != str(tensor.dtype).removeprefix("torch."):
                raise RuntimeError(
                    f"ModelExpress transfer_engine: dtype mismatch for {name}: "
                    f"source={weight_info.dtype}, local={tensor.dtype}"
                )
        if local_size == 0:
            continue
        ranges.append((tensor.data_ptr(), weight_info.addr, local_size))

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
    _pending_transfer_engine_receives[owner] = (None, transfer_engine, tensors)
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
        _pending_transfer_engine_receives[owner] = (ticket, transfer_engine, tensors)
        _drain_ticket(ticket, global_rank, sum(lengths))
    except Exception as exc:
        raise TransferEngineReceiveError(
            "ModelExpress transfer_engine: receive raised with unknown "
            "completion; operation and buffers retained"
        ) from exc
    del _pending_transfer_engine_receives[owner]
    if ticket.status.name != "COMPLETED":
        raise RuntimeError(
            "ModelExpress transfer_engine: receive failed after draining "
            f"with status={ticket.status}"
        )


def _drain_ticket(ticket, global_rank: int, batch_bytes: int) -> None:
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
    *,
    registered_ptrs: set[int] | None = None,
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

    if registered_ptrs is None:
        registered_ptrs = set()
    elif registered_ptrs:
        raise StrategyRecoveryError("Previous Mooncake weight storage is still registered")
    for attempt, registration_regions in attempts:
        registered_bytes = 0
        try:
            for addr, size in registration_regions:
                ret = transfer_engine.register_memory(addr, size)
                if ret != 0:
                    raise RuntimeError(f"register_memory returned error={ret}")
                registered_ptrs.add(addr)
                registered_bytes += size
        except Exception as exc:
            rolled_back = unregister_memory(registered_ptrs, transfer_engine)
            logger.warning(
                "TransferEngine registration failed (%s attempt, %s)",
                attempt,
                exc,
            )
            if not rolled_back:
                raise StrategyRecoveryError(
                    f"Could not roll back Mooncake registration: {exc}"
                ) from exc
            if attempt == "original":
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


def unregister_memory(
    registered_ptrs: set[int],
    transfer_engine,
) -> bool:
    """Try every registered base and report whether all were unregistered."""
    for addr in registered_ptrs.copy():
        try:
            ret = transfer_engine.unregister_memory(addr)
            if ret == 0:
                registered_ptrs.remove(addr)
            else:
                logger.warning(
                    "ModelExpress transfer_engine: unregister_memory failed "
                    "for address %s, error=%s",
                    addr,
                    ret,
                )
        except Exception:
            logger.exception(
                "ModelExpress transfer_engine: unregister_memory raised "
                "for address %s",
                addr,
            )
    return not registered_ptrs
