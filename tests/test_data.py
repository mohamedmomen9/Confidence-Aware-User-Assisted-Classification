import numpy as np
import pytest

from cauac.config import load_config
from cauac.data import Split, drop_overlap, load_dataset_bundle, subset


def test_subset_keeps_oos():
    labels = np.array([-1] + [i % 5 for i in range(499)], dtype=np.int64)
    s = Split([f"t{i}" for i in range(500)], labels)
    for seed in range(5):
        sub = subset(s, 20, seed)
        assert len(sub.texts) == len(sub.labels) == 20
        assert (sub.labels == -1).sum() >= 1
        assert sub.labels.dtype == np.int64


def test_subset_noop_and_deterministic():
    s = Split(["a", "b", "c"], np.array([0, 1, 2], dtype=np.int64))
    assert len(subset(s, 10, 0).texts) == 3
    big = Split([str(i) for i in range(100)], np.arange(100, dtype=np.int64) % 4)
    assert subset(big, 10, 1).texts == subset(big, 10, 1).texts


@pytest.mark.network
def test_clinc_plus_sizes():
    b = load_dataset_bundle(load_config("configs/clinc_plus.yaml"))
    assert (len(b.train.texts), len(b.val.texts), len(b.test.texts)) == (15250, 3100, 5500)
    assert (b.test.labels == -1).sum() == 1000
    assert len(b.intent_names) == 150 and "oos" not in b.intent_names
    assert b.has_oos and b.extra_test == {}
    assert b.train.labels.max() == 149


@pytest.mark.network
def test_sst2_split():
    b = load_dataset_bundle(load_config("configs/sst2.yaml"))
    assert len(b.test.texts) == 872
    assert abs(len(b.val.texts) - 6735) <= 1
    assert len(b.train.texts) + len(b.val.texts) == 67349
    assert (b.train.labels == -1).sum() == 0 and (b.test.labels == -1).sum() == 0
    assert not b.has_oos
    b2 = load_dataset_bundle(load_config("configs/sst2.yaml"))
    assert b.val.texts == b2.val.texts


@pytest.mark.network
def test_banking_sizes():
    b = load_dataset_bundle(load_config("configs/banking77_oos.yaml"))
    assert len(b.intent_names) == 50
    assert b.intent_names == sorted(b.intent_names)
    assert (b.train.labels >= 0).sum() == 5905 and (b.train.labels == -1).sum() == 250
    assert (b.val.labels >= 0).sum() == 1505 and (b.val.labels == -1).sum() == 629
    assert len(b.test.texts) == 2000 and (b.test.labels == -1).sum() == 0
    assert len(b.extra_test["id_oos"].texts) == 1080
    assert len(b.extra_test["ood_oos"].texts) == 1000
    assert (b.extra_test["id_oos"].labels == -1).all()
    assert b.has_oos


@pytest.mark.network
def test_debug_subsets():
    b = load_dataset_bundle(load_config("configs/clinc_plus.yaml", {"debug": True}))
    assert len(b.train.texts) == 300 and len(b.val.texts) == 200 and len(b.test.texts) == 200
    assert (b.train.labels == -1).sum() >= 1


def test_drop_overlap():
    s = Split(["Hello  World", "other", " x "], np.array([0, 1, -1], dtype=np.int64))
    out, n = drop_overlap(s, ["hello world", "X"])
    assert n == 2 and out.texts == ["other"] and out.labels.tolist() == [1]


@pytest.mark.network
def test_banking_overlap():
    b = load_dataset_bundle(load_config("configs/banking77_oos.yaml"))
    assert drop_overlap(b.val, b.train.texts)[1] == 0
    # Raw-release duplicates, deliberately not dropped (held-out sets must stay as released):
    # 2 in-scope test utterances duplicate train rows (same label); 4 empty-string
    # id-oos test rows match one empty train row.
    assert drop_overlap(b.test, b.train.texts)[1] == 2
    assert drop_overlap(b.extra_test["id_oos"], b.train.texts)[1] == 4
    assert drop_overlap(b.extra_test["ood_oos"], b.train.texts)[1] == 0
