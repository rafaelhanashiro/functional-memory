"""The offline sampler and Arrow packer need no model, credentials or network."""

import hashlib
import json

import numpy as np
import pytest

from scaffolds.transformer.data import lotsa, lotsa_prepare


def _local(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    cache = tmp_path / "raw"
    root = tmp_path / "packed"
    for i, (name, freq) in enumerate(zip(lotsa.SMOKE, ("H", "M", "Q-DEC"), strict=True)):
        path = cache / name / "example.arrow"
        path.parent.mkdir(parents=True)
        rows = [[0., 1., None, 2., 3.], [1., 2.], [], [4., 5., 6., 7.]]
        if i == 0:
            rows = [np.arange(1000, dtype=np.float32)]
        data = pa.table({"target": rows, "freq": [freq] * len(rows)})
        with pa.ipc.new_stream(str(path), data.schema) as f:
            f.write_table(data)
        monkeypatch.setitem(lotsa.SOURCES["corpora"], name, [
            {"file": str(path.relative_to(cache)), "size": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        ])
    lotsa_prepare.prepare(root, "smoke", cache)
    monkeypatch.setattr(lotsa, "CORPUS", tmp_path)
    (tmp_path / "manifest-smoke.json").write_bytes((root / "manifest.json").read_bytes())
    return root


def test_sources_are_pinned_and_disjoint():
    names = lotsa.names("full")
    assert len(names) == 78
    assert not set(names).intersection(lotsa.SOURCES["gift_eval"] + ["solar_power", "weather"])
    assert all(len(f["sha256"]) == 64 for n in names for f in lotsa.SOURCES["corpora"][n])
    with pytest.raises(ValueError):
        lotsa.names("all")


def test_multivariate_channel_isolation():
    pa = pytest.importorskip("pyarrow")
    targets = pa.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]],
                       type=pa.list_(pa.list_(pa.float32()), 2))
    batch = pa.record_batch({"target": targets})
    values, ix = lotsa_prepare.series(batch)
    np.testing.assert_array_equal(values, np.arange(1., 9.))
    np.testing.assert_array_equal(ix, [0, 2, 4, 6, 8])


def test_determinism_and_padding(tmp_path, monkeypatch):
    root = _local(tmp_path, monkeypatch)
    assert lotsa.verify(root, "smoke") == lotsa.digest(root / "manifest.json")
    sampler = lotsa.BatchSampler(root)
    np.testing.assert_allclose(sampler.weights, [.7, .2, .1])
    assert sampler.corpora[1].index.shape == (2, 2)
    x, observed = sampler.batch(5, 128, 128, 16)
    assert x.dtype == np.float32 and observed.dtype == bool
    assert x.shape == observed.shape == (128, 144)
    assert np.isfinite(x).all() and (x[~observed] == 0).all()
    assert np.all(observed[:, :128].sum(axis=-1) >= 2)
    assert np.all(observed[:, 128:].any(axis=-1))
    assert np.any(~observed[:, 0])
    assert not np.array_equal(sampler.batch(4, 128, 128, 16)[0], x)
    resumed = lotsa.BatchSampler(root).batch(5, 128, 128, 16)
    np.testing.assert_array_equal(x, resumed[0])
    np.testing.assert_array_equal(observed, resumed[1])
    assert not np.array_equal(lotsa.BatchSampler(root, seed=12).batch(5, 128, 128, 16)[0], x)


def test_integrity_and_overlap(tmp_path, monkeypatch):
    root = _local(tmp_path, monkeypatch)
    data_file = root / lotsa.SMOKE[0] / "values.f32"
    data_file.write_bytes(bytes(data_file.stat().st_size))
    with pytest.raises(ValueError, match="Checksum"):
        lotsa.verify(root, "smoke")
    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["corpora"][0]["name"] = "electricity"
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="overlap"):
        lotsa.BatchSampler(root)

def test_sampler_rejects_modified_weights_even_with_valid_files(tmp_path, monkeypatch):
    root = _local(tmp_path, monkeypatch)
    path = root / "manifest.json"
    info = json.loads(path.read_text())
    info["corpora"][0]["group"] = "quarterly_yearly"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="pinned"):
        lotsa.BatchSampler(root)


def test_small_window_has_usable_targets(tmp_path, monkeypatch):
    root = _local(tmp_path, monkeypatch)
    _, mask = lotsa.BatchSampler(root).batch(11, 100, 2, 1)
    assert mask.all()
