import numpy as np

from beamz.optimization.adjoint_memmap import (
    ForwardFieldChunkWriter,
    MemmapConfig,
    ReverseFieldChunkReader,
)


def test_reused_input_and_retained_reverse_views(tmp_path):
    directory = tmp_path / "chunks"
    writer = ForwardFieldChunkWriter(MemmapConfig(str(directory), 2), ("Ez",), (2,))
    source = np.memmap(tmp_path / "input", dtype="float32", mode="w+", shape=(2,))
    for value in range(5):
        source[:] = value
        writer.append({"Ez": source})
    writer.finalize()
    del source
    (tmp_path / "input").unlink()

    reader = ReverseFieldChunkReader(str(directory), delete_consumed=True)
    views = [chunk["Ez"][:, 0] for _, chunk in reader.iter_chunks_reverse()]
    assert not list(directory.glob("chunk_*"))
    assert all(
        isinstance(view, np.memmap) and not view.flags.writeable for view in views
    )
    np.testing.assert_array_equal(np.concatenate(views), [4, 2, 3, 0, 1])
