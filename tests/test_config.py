import glob
import os
import re

from src.segmentation import config

PACKAGE_DIR = os.path.dirname(config.__file__)
FORBIDDEN_DEFAULTS = [
    r'=\s*"gpt-4o"',
    r'=\s*"gemma2:2b"',
    r"lmin:\s*int\s*=\s*[1-9]",
    r"lmax:\s*int\s*=\s*\d",
    r"fixed_cost:\s*float\s*=\s*\d",
    r"coherence_lambda:\s*float\s*=\s*0\.[1-9]",
    r"overlap_mu:\s*float\s*=\s*\d",
    r"en_core_web_sm",
    r"all-MiniLM",
]


def test_defaults_are_defined_only_in_config():
    offenders = []
    for path in glob.glob(os.path.join(PACKAGE_DIR, "*.py")):
        if os.path.basename(path) == "config.py":
            continue
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if any(re.search(pattern, line) for pattern in FORBIDDEN_DEFAULTS):
                    offenders.append(f"{os.path.basename(path)}:{number}: {line.strip()}")
    assert offenders == []


def test_canonical_limits_are_consistent():
    assert 0 < config.LMIN <= config.LMAX
    assert config.SLIDING_WINDOW_OVERLAP < config.LMAX
    assert all(config.LMIN < value < config.LLM_NUM_CTX for value in config.LMAX_LONG)
