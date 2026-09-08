"""Shared fixtures for the mcartest suite."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def mcar_df():
    """Data where missingness is unrelated to any value (true MCAR)."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=300),
            "b": rng.normal(size=300),
            "c": rng.normal(size=300),
        }
    )
    # knock out cells at random, independent of the data itself
    mask = rng.random(size=df.shape) < 0.2
    return df.mask(mask)


@pytest.fixture
def mar_df():
    """Data where missingness in 'b' depends on 'a' (not MCAR)."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=400),
            "b": rng.normal(size=400),
            "c": rng.normal(size=400),
        }
    )
    # b goes missing only in the upper tail of a: a strong, detectable link
    df.loc[df["a"] > 0.5, "b"] = np.nan
    return df


@pytest.fixture
def mixed_dtype_df(mcar_df):
    """MCAR data with a non-numeric column bolted on."""
    df = mcar_df.copy()
    df["label"] = "category_" + (df.index % 3).astype(str)
    return df
