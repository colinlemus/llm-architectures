import os

import numpy as np
import pytest


@pytest.fixture
def g():
    """Random generator for test data. Set LLM_ARCH_SEED to check that results do not hinge on one seed."""
    return np.random.default_rng(int(os.environ.get("LLM_ARCH_SEED", "1234")))
