import gzip
import struct

import numpy as np
import pytest

from mllib.data import read_idx


@pytest.mark.parametrize("compressed", [False, True])
def test_reads_uint8_idx(tmp_path, compressed):
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    content = struct.pack(">BBBBIII", 0, 0, 8, 3, *pixels.shape) + pixels.tobytes()
    path = tmp_path / ("images.gz" if compressed else "images")
    path.write_bytes(gzip.compress(content) if compressed else content)
    np.testing.assert_array_equal(read_idx(path), pixels)
    assert read_idx(path).dtype == np.uint8


@pytest.mark.parametrize("content", [b"", b"\0\0\t\1", b"\0\0\x08\2\0", b"\0\0\x08\1\0\0\0\2\0"])
def test_rejects_malformed_idx(tmp_path, content):
    path = tmp_path / "invalid"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="IDX"):
        read_idx(path)
