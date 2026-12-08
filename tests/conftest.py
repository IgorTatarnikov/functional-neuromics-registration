import pytest


@pytest.fixture
def gpu():
    """Skip the test unless cupy imports and sees a CUDA device."""
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("cupy / CUDA unavailable")
