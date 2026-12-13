"""Trucking Crash Risk V2 (small-fleet model). V1 code lives in app/ and is not modified here."""

import os
import sys

# pyarrow.dataset imports the optional pyarrow.substrait module inside try/except ImportError.
# V2 never uses Substrait, and Windows Smart App Control intermittently blocks the unsigned
# arrow_substrait.dll. A None entry makes that import raise ImportError, so the DLL is never loaded.
# Has no effect if pyarrow.dataset was imported before src.v2. Set V2_ALLOW_SUBSTRAIT=1 to opt out.
if not os.environ.get("V2_ALLOW_SUBSTRAIT") and "pyarrow.substrait" not in sys.modules:
    sys.modules["pyarrow.substrait"] = None
