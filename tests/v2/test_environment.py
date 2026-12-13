"""Runtime dependencies used by the V2 pipeline, and the optional-Substrait guard."""

import subprocess
import sys

from src.v2.config import ROOT

CHECK = r"""
import ctypes, sys
import pandas as pd
import src.v2
import pyarrow.parquet as pq
import duckdb, xgboost
df = pd.DataFrame({"a": [1, 2, 3]})
df.to_parquet(sys.argv[1], index=False)
assert pd.read_parquet(sys.argv[1]).equals(df)
assert pq.read_table(sys.argv[1]).num_rows == 3
assert duckdb.connect().execute(f"SELECT sum(a) FROM read_parquet('{sys.argv[1]}')").fetchone()[0] == 6
k = ctypes.WinDLL("kernel32") if sys.platform == "win32" else None
if k:
    k.GetModuleHandleW.restype = ctypes.c_void_p
    print("substrait_loaded", bool(k.GetModuleHandleW("arrow_substrait.dll")))
"""


def test_parquet_stack_without_substrait(tmp_path):
    out = subprocess.run([sys.executable, "-c", CHECK, (tmp_path / "t.parquet").as_posix()], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    if sys.platform == "win32":
        assert "substrait_loaded False" in out.stdout
