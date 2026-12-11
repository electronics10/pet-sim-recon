"""Setup shared by all tests."""

import cupy
import pytest


@pytest.fixture(autouse=True, scope="module")
def release_gpu_memory():
    """After each test module, give the GPU memory cupy keeps for reuse back to the driver.

    A later test may run MCGPU-PET, a separate process, which can only use memory the driver has free.
    """
    yield
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()
