"""Five-class regex baseline from the original study."""

import re
import time

import numpy as np


# First matching class wins.
_RULES: list[tuple[int, re.Pattern]] = [
    # --- класс 3: privilege escalation ---
    (3, re.compile(
        r"GRANT\s+\w|REVOKE\s+\w|xp_cmdshell|xp_dirtree|UTL_FILE|UTL_HTTP"
        r"|CREATE\s+USER|ALTER\s+USER|CREATE\s+ROLE|sys\.all_tables"
        r"|information_schema\s*\.\s*user|pg_shadow|mysql\.user",
        re.IGNORECASE,
    )),
    # --- класс 4: exfiltration ---
    (4, re.compile(
        r"INTO\s+OUTFILE|INTO\s+DUMPFILE|COPY\s+TO|LOAD_FILE\s*\("
        r"|UTL_HTTP\.request|xp_dirtree\s*\(",
        re.IGNORECASE,
    )),
    # --- класс 2: obfuscation ---
    (2, re.compile(
        r"0x[0-9a-fA-F]{2,}|CHAR\s*\(\s*\d|/\*.*?\*/|"
        r"--\s*\w|\|\|\s*'|\bCONCAT\s*\(|%[0-9a-fA-F]{2}",
        re.IGNORECASE,
    )),
    # --- класс 1: sqli ---
    (1, re.compile(
        r"\bOR\b\s+[\'\d].*=.*[\'\d]|\bAND\b\s+[\'\d].*=.*[\'\d]"
        r"|UNION\s+(ALL\s+)?SELECT|\bSLEEP\s*\(|\bWAITFOR\b"
        r"|BENCHMARK\s*\(|DROP\s+TABLE|TRUNCATE\s+TABLE"
        r"|;\s*(SELECT|INSERT|UPDATE|DELETE|DROP)"
        r"|'\s*OR\s*'|1\s*=\s*1|' --",
        re.IGNORECASE,
    )),
]


class RegexDetector:
    def predict(self, queries: list[str]) -> np.ndarray:
        results = []
        for q in queries:
            label = 0
            for cls, pattern in _RULES:
                if pattern.search(q):
                    label = cls
                    break
            results.append(label)
        return np.array(results)

    def predict_timed(self, queries: list[str]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        preds = self.predict(queries)
        return preds, time.perf_counter() - t0
