"""The sqlite_vec import-order item: the packing is inline, the gated
import is gone, and the bytes are identical to what sqlite-vec wrote."""

import pathlib

CONVERTERS = "letta/helpers/converters.py"
SQLITE_FUNCTIONS = "letta/orm/sqlite_functions.py"


def _converters():
    return pathlib.Path(CONVERTERS).read_text()


def _sqlite_functions():
    return pathlib.Path(SQLITE_FUNCTIONS).read_text()


def test_no_module_conditional_sqlite_vec_import_remains():
    for source in (_converters(), _sqlite_functions()):
        assert "import sqlite_vec" not in source, "the conditional import must be gone entirely"
        assert "if settings.database_engine == DatabaseChoice.SQLITE:\n    import" not in source


def test_the_packing_is_inline_and_native_float32():
    source = _converters()
    assert "np.asarray(vector, dtype=np.float32).tobytes()" in source, (
        "serialize_vector packs via float32 tobytes — byte-identical to sqlite-vec's struct.pack"
    )
    functions = _sqlite_functions()
    assert "np.asarray(arr, dtype=np.float32).tobytes()" in functions


def test_serialize_vector_matches_sqlite_vec_byte_for_byte():
    import numpy as np

    from letta.helpers.converters import serialize_vector

    vector = [0.25, -1.5, 3.75, 1e6, -2e-5]
    ours = serialize_vector(vector)
    try:
        import sqlite_vec
    except ImportError:
        sqlite_vec = None
    if sqlite_vec is not None:
        assert ours == sqlite_vec.serialize_float32(vector), "the inline packing must be byte-identical"
    assert len(ours) == 4 * len(vector)
    assert np.allclose(np.frombuffer(ours, dtype=np.float32), np.array(vector, dtype=np.float32))
