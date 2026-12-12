"""Concurrent launches of independent per-sub-block kernels on one device.

The line kernels of the implicit solver are launched once per sub-block, and one sub-block has only
a few hundred lines (threads): a single launch keeps a small fraction of a GPU busy. Kernels that
write disjoint memory (one sub-block each) can run at the same time on several CUDA streams. Each
stream first waits for the work already queued on the device's current stream, and the current
stream waits for all of them afterwards, so the code that follows (halo exchange, reductions) sees
their results. The kernels are the same and so is every value they write: results are bitwise
those of sequential launches. CPU devices launch in order.
"""

import warp as wp

_STREAMS: dict[str, list] = {}


def _streams(device, n: int) -> list:
    """The first n extra streams of a CUDA device (created once and reused)."""
    pool = _STREAMS.setdefault(str(device), [])
    while len(pool) < n:
        pool.append(wp.Stream(device))
    return pool[:n]


def launch_concurrent(launches, max_streams: int) -> None:
    """``launches``: (kernel, dim, inputs, outputs, device) tuples whose kernels write disjoint
    memory, or lists of such tuples (one device) that must run in order: a chain stays on one
    stream. Those on a CUDA device run round-robin on up to ``max_streams`` streams, ordered after
    the device's current stream, which waits for them; with ``max_streams`` <= 1, a single item on
    the device, or a CPU device, they launch in order on the current stream."""
    groups: dict[str, list] = {}
    for item in launches:
        chain = item if isinstance(item, list) else [item]
        groups.setdefault(str(wp.get_device(chain[0][4])), []).append(chain)
    for chains in groups.values():
        dev = wp.get_device(chains[0][0][4])
        n = min(max_streams, len(chains))
        if not dev.is_cuda or n <= 1:
            for chain in chains:
                for kernel, dim, inputs, outputs, _ in chain:
                    wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=dev)
            continue
        main = wp.get_stream(dev)
        streams = _streams(dev, n)
        for st in streams:
            st.wait_stream(main)
        for i, chain in enumerate(chains):
            for kernel, dim, inputs, outputs, _ in chain:
                wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=dev, stream=streams[i % n])
        for st in streams:
            main.wait_stream(st)
