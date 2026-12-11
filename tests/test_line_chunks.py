"""Per-line computations in chunks: the same values as computing all lines at once (docs/projector.md)."""

import math

import numpy as np
import pytest

from pet_sim_recon.mcgpu.input_file import SinogramSettings
from pet_sim_recon.mcgpu.sinogram_layout import summed_bin_lines
from pet_sim_recon.recon.line_chunks import per_line_in_chunks
from pet_sim_recon.recon.system_model import etendue_mm2
from pet_sim_recon.scanner import Scanner

# A small scanner, span 1: 4 rings of 16 crystals, 1152 lines (720 A lines and 432 B lines).
SCANNER = Scanner(radius_mm=10.0, axial_fov_mm=4.0, num_rings=4, num_crystals_per_ring=16)
SINOGRAM = SinogramSettings(
    num_angular_bins=8, num_radial_bins=9, num_axial_slices=7, max_ring_difference=3, span=1
)
LINES = summed_bin_lines(SCANNER, SINOGRAM)


@pytest.mark.parametrize("lines_per_chunk", [7, 1152, 5000])  # uneven split, exactly one chunk, more than all lines
def test_chunked_etendue_equals_the_whole_array_exactly(lines_per_chunk):
    start, end = LINES.start_mm_zyx, LINES.end_mm_zyx
    whole = etendue_mm2(start, end, SCANNER)
    chunked = per_line_in_chunks(etendue_mm2, start, end, SCANNER, lines_per_chunk=lines_per_chunk)
    assert len(start) == 1152 and chunked.dtype == np.float32
    np.testing.assert_array_equal(chunked, whole)


def test_chunked_etendue_equals_the_whole_array_exactly_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    start, end = cupy.asarray(LINES.start_mm_zyx), cupy.asarray(LINES.end_mm_zyx)
    whole = etendue_mm2(start, end, SCANNER)
    chunked = per_line_in_chunks(etendue_mm2, start, end, SCANNER, lines_per_chunk=7)
    assert isinstance(chunked, cupy.ndarray)
    cupy.testing.assert_array_equal(chunked, whole)


def test_values_keep_the_end_points_dtype():
    start, end = LINES.start_mm_zyx.astype(np.float64), LINES.end_mm_zyx.astype(np.float64)
    assert per_line_in_chunks(etendue_mm2, start, end, SCANNER, lines_per_chunk=7).dtype == np.float64


def test_a_function_that_mixes_lines_is_not_chunk_safe():
    """Why the docstring requires each line on its own: a share of the total depends on which lines share a chunk."""

    def share_of_total_length(start, end):
        length = np.linalg.norm(end - start, axis=1)
        return length / length.sum()

    start, end = LINES.start_mm_zyx, LINES.end_mm_zyx
    whole = share_of_total_length(start, end)
    chunked = per_line_in_chunks(share_of_total_length, start, end, lines_per_chunk=7)
    num_chunks = math.ceil(len(start) / 7)  # 165, the last one short
    assert whole.sum() == pytest.approx(1.0, rel=1e-4)
    assert chunked.sum() == pytest.approx(num_chunks, rel=1e-4)  # each chunk's shares add up to 1
