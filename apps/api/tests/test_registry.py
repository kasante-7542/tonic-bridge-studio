import hashlib

import pytest

from tonicbridge import registry


def test_allowed_model_passes():
    assert registry.require("kim-melband-roformer-vocals").stage == "separate"


def test_dev_only_needs_dev_mode():
    assert registry.require("sepacap", allow_dev_only=True).id == "sepacap"
    with pytest.raises(registry.ModelNotAllowed):
        registry.require("sepacap", allow_dev_only=False)


@pytest.mark.parametrize("model_id", ["dptnet-jacappella", "demucs", "scnet-masked-choir", "not-a-model"])
def test_benchmark_blocked_and_unknown_never_run(model_id):
    with pytest.raises(registry.ModelNotAllowed):
        registry.require(model_id, allow_dev_only=True)


def test_checksum_pin(tmp_path):
    f = tmp_path / "w.ckpt"
    f.write_bytes(b"weights")
    entry = registry.load_registry()["sepacap"].model_copy(update={"sha256": hashlib.sha256(b"weights").hexdigest()})
    registry.verify_file(entry, f)
    f.write_bytes(b"tampered")
    with pytest.raises(registry.ChecksumMismatch):
        registry.verify_file(entry, f)


def test_verify_file_hashes_once_until_the_file_changes(tmp_path, monkeypatch):
    import hashlib
    import os

    from tonicbridge import registry

    f = tmp_path / "w.ckpt"
    f.write_bytes(b"weights")
    entry = registry.load_registry()["kim-melband-roformer-vocals"].model_copy(
        update={"sha256": hashlib.sha256(b"weights").hexdigest()})
    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(registry.hashlib, "sha256", lambda *a: calls.append(1) or real(*a))
    registry.verify_file(entry, f)
    registry.verify_file(entry, f)
    assert len(calls) == 1
    f.write_bytes(b"tampered")
    os.utime(f, ns=(1, 1))
    import pytest
    with pytest.raises(registry.ChecksumMismatch):
        registry.verify_file(entry, f)
