"""Per-line computations a chunk of lines at a time, so their temporary arrays stay small (docs/projector.md)."""

import cupy

LINES_PER_CHUNK = 10_000_000  # 0.24 GB of end points; etendue_mm2's temporaries stay below about 1 GB


def per_line_in_chunks(function, start_mm_zyx, end_mm_zyx, *args, lines_per_chunk=LINES_PER_CHUNK):
    """function(start, end, *args) for every line, lines_per_chunk lines at a time. One value per line.

    function must treat each line on its own, as etendue_mm2 does; then chunking doesn't change any value. The
    values get the end points' dtype.
    """
    xp = cupy.get_array_module(start_mm_zyx)  # numpy for numpy arrays, cupy for cupy arrays
    values = xp.empty(len(start_mm_zyx), dtype=start_mm_zyx.dtype)
    for first in range(0, len(start_mm_zyx), lines_per_chunk):
        lines = slice(first, first + lines_per_chunk)
        values[lines] = function(start_mm_zyx[lines], end_mm_zyx[lines], *args)
    return values