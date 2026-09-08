import inspect

import pandas as pd
import numpy as np
import pytest

import mcartest.mcar_stats_tests as mcar_stats_tests
from mcartest.mcar_stats_tests import (
    MCARTest,
    _maybe_tqdm,
)

# ---------------------------------------------------------------------------
# _maybe_tqdm
# ---------------------------------------------------------------------------


class TestMaybeTqdm:
    def test_disabled_returns_the_iterable_unchanged(self):
        """The passthrough must be the same object, not a copy or a wrapper."""
        it = range(5)
        assert _maybe_tqdm(it, False) is it

    def test_disabled_never_touches_tqdm(self, monkeypatch):
        """Passthrough must work even when tqdm is not installed."""
        monkeypatch.setattr(mcar_stats_tests, "tqdm", None)
        assert list(_maybe_tqdm([1, 2, 3], False)) == [1, 2, 3]

    def test_enabled_wraps_but_preserves_contents(self):
        wrapped = _maybe_tqdm([1, 2, 3], True, leave=False)
        assert wrapped is not None
        assert list(wrapped) == [1, 2, 3]

    def test_enabled_forwards_kwargs(self):
        wrapped = _maybe_tqdm(range(3), True, desc="custom label", leave=False)
        assert wrapped.desc == "custom label"
        list(wrapped)  # drain so the bar closes cleanly

    def test_enabled_without_tqdm_raises(self, monkeypatch):
        monkeypatch.setattr(mcar_stats_tests, "tqdm", None)
        with pytest.raises(ImportError, match="pip install tqdm"):
            _maybe_tqdm([1, 2, 3], True)


# ---------------------------------------------------------------------------
# progress plumbing
# ---------------------------------------------------------------------------


class TestProgressFlag:
    def test_ttests_default_is_off(self):
        """progress must default to False so existing callers are unaffected."""
        sig = inspect.signature(MCARTest.mcar_t_tests)
        assert sig.parameters["progress"].default is False

    def test_little_default_is_off(self):
        sig = inspect.signature(MCARTest.little_mcar_test)
        assert sig.parameters["progress"].default is False

    def test_ttests_results_identical_either_way(self, mcar_df):
        """A progress bar is cosmetic; it must not change a single value."""
        quiet = MCARTest.mcar_t_tests(mcar_df)
        loud = MCARTest.mcar_t_tests(mcar_df, progress=True)
        pd.testing.assert_frame_equal(quiet, loud)

    def test_ttests_effect_matrix_identical_either_way(self, mcar_df):
        _, quiet = MCARTest.mcar_t_tests(mcar_df, effect_size=True)
        _, loud = MCARTest.mcar_t_tests(mcar_df, effect_size=True, progress=True)
        pd.testing.assert_frame_equal(quiet, loud)

    def test_little_result_identical_either_way(self, mcar_df):
        quiet = MCARTest.little_mcar_test(mcar_df)
        loud = MCARTest.little_mcar_test(mcar_df, progress=True)
        assert loud == pytest.approx(quiet)

    def test_progress_composes_with_other_flags(self, mar_df):
        plain = MCARTest.mcar_t_tests(mar_df, label_both=True)
        with_bar = MCARTest.mcar_t_tests(mar_df, label_both=True, progress=True)
        pd.testing.assert_frame_equal(plain, with_bar)


class TestProgressOnInstance:
    def test_constructor_stores_the_flag(self):
        assert MCARTest(method="ttest", progress=True).progress is True

    def test_constructor_defaults_to_off(self):
        assert MCARTest(method="little").progress is False

    def test_call_threads_progress_to_ttests(self, mcar_df, monkeypatch):
        """__call__ must forward self.progress, not silently drop it."""
        seen = {}
        original = MCARTest.mcar_t_tests

        def spy(X, **kwargs):
            seen.update(kwargs)
            return original(X, **kwargs)

        monkeypatch.setattr(MCARTest, "mcar_t_tests", staticmethod(spy))
        MCARTest(method="ttest", progress=True)(mcar_df)
        assert seen.get("progress") is True

    def test_call_threads_progress_to_little(self, mcar_df, monkeypatch):
        seen = {}
        original = MCARTest.little_mcar_test

        def spy(X, **kwargs):
            seen.update(kwargs)
            return original(X, **kwargs)

        monkeypatch.setattr(MCARTest, "little_mcar_test", staticmethod(spy))
        MCARTest(method="little", progress=True)(mcar_df)
        assert seen.get("progress") is True

    def test_call_results_match_the_static_path(self, mcar_df):
        instance = MCARTest(method="ttest", progress=True)(mcar_df)
        static = MCARTest.mcar_t_tests(mcar_df)
        pd.testing.assert_frame_equal(instance, static)


# ---------------------------------------------------------------------------
# Diagonal handling
# ---------------------------------------------------------------------------


class TestDiagonal:
    def test_pvalue_diagonal_is_nan(self, mcar_df):
        """A variable tested against itself has no defined p-value."""
        pvals = MCARTest.mcar_t_tests(mcar_df)
        assert pd.isna(np.diag(pvals.to_numpy())).all()

    def test_pvalue_diagonal_is_not_zero(self, mcar_df):
        """Regression guard: skipping the diagonal must not leave it at the
        matrix fill value, which would read as a significant result."""
        pvals = MCARTest.mcar_t_tests(mcar_df)
        assert not (np.diag(pvals.to_numpy()) == 0).any()

    def test_effect_diagonal_is_nan(self, mcar_df):
        _, effects = MCARTest.mcar_t_tests(mcar_df, effect_size=True)
        assert pd.isna(np.diag(effects.to_numpy())).all()

    def test_diagonal_is_blank_under_label_both(self, mcar_df):
        both = MCARTest.mcar_t_tests(mcar_df, label_both=True)
        assert (np.diag(both.to_numpy()) == "").all()

    def test_diagonal_is_blank_under_effect_gating(self, mar_df):
        _, effects = MCARTest.mcar_t_tests(
            mar_df, effect_size=True, effect_if_not_mcar=True
        )
        assert (np.diag(effects.to_numpy()) == "").all()

    def test_every_off_diagonal_cell_is_computed(self, mcar_df):
        """With missingness in every column, no off-diagonal test is skipped."""
        pvals = MCARTest.mcar_t_tests(mcar_df)
        off_diagonal = ~np.eye(pvals.shape[0], dtype=bool)
        assert pvals.notna().to_numpy()[off_diagonal].all()

    def test_complete_column_row_is_untestable(self, mar_df):
        """A column with no missing values yields a blank row, not a false
        'not MCAR' verdict."""
        assert mar_df["a"].notna().all()
        both = MCARTest.mcar_t_tests(mar_df, label_both=True)
        assert (both.loc["a"] == "").all()
