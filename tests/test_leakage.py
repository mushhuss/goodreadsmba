"""Leakage checks on the processed sample profile (skipped if it hasn't been built)."""
import pandas as pd
import pytest

from gmba.config import load_config

cfg = load_config("sample")
P = cfg["paths"].processed
pytestmark = pytest.mark.skipif(not (P / "catalog_s0.parquet").exists(), reason="sample profile not built")


def test_holdout_users_are_in_their_partition():
    split = pd.read_parquet(P / "user_split.parquet")
    for seed in cfg["seeds"]:
        role = split.set_index("user_id")[f"role_s{seed}"]
        val = pd.read_parquet(P / f"holdout_val_s{seed}.parquet")
        tr = pd.read_parquet(P / f"holdout_trainsample_s{seed}.parquet")
        assert set(role[val.user_id.unique()]) == {"val"}
        assert set(role[tr.user_id.unique()]) == {"train"}
    test = pd.read_parquet(P / "sealed" / "holdout_test_s0.parquet")
    assert set(split.set_index("user_id").role_s0[test.user_id.unique()]) == {"test"}
    # test users are identical under every seed
    assert all((split[f"role_s{s}"] == "test").equals(split.role_s0 == "test") for s in cfg["seeds"])


def test_catalog_counts_come_from_train_users_only():
    uw = pd.read_parquet(P / "user_work.parquet")
    split = pd.read_parquet(P / "user_split.parquet")
    pos = uw[(uw.is_read == 1) & (uw.rating >= cfg["positive"]["min_rating"])].merge(split, on="user_id")
    expect = pos[pos.role_s0 == "train"].groupby("work_key").size()
    cat = pd.read_parquet(P / "catalog_s0.parquet").set_index("work_key").n_pos
    assert (expect.reindex(cat.index) == cat).all()


def test_sealed_test_needs_final_flag():
    from gmba.split import load_holdout
    with pytest.raises(PermissionError):
        load_holdout(cfg, "test", 0)
