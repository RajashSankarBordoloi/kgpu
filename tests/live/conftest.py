"""Live tests run against the real Kaggle API with the tester's own login, using free CPU sessions only.

Opt in with KGPU_LIVE=1. They create (and reuse) one private notebook named `kgpu-livetest` in the tester's
account. Nothing here depends on any particular account.
"""

from __future__ import annotations

import os

import pytest

from kgpu.auth import load_credentials
from kgpu.kaggle_client import Kaggle, KernelRef


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("KGPU_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live Kaggle test: set KGPU_LIVE=1 to run (uses free CPU sessions)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def kaggle() -> Kaggle:
    return Kaggle(load_credentials())


@pytest.fixture(scope="session")
def livetest_ref(kaggle: Kaggle) -> KernelRef:
    return KernelRef(kaggle.username, "kgpu-livetest")
