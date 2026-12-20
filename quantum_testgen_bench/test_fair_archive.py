import pytest
from fair_archive import Archive
from agent_relay import SuiteSnapshots
from exp2_run_store import InvalidCache,atomic_json,read_json

def test_cutoff(tmp_path,monkeypatch):
    archive=Archive(tmp_path,"a"*32)
    snap=SuiteSnapshots(archive)
    for tick in [9,10,19,20,21]:
        with monkeypatch.context() as m:
            m.setattr("fair_archive.time.monotonic_ns",lambda:tick)
            snap.observe(f"def test_{tick}(): pass")
    assert archive.recover(10,20)["code"]=="def test_19(): pass"
    assert archive.recover(11,19) is None
    assert Archive(tmp_path,"b"*32).recover(10,20) is None

def test_checksum(tmp_path):
    archive=Archive(tmp_path,"f"*32)
    SuiteSnapshots(archive).observe("def test_example(): pass")
    path=next(archive.root.glob("*.json"))
    row=read_json(path)
    atomic_json(path,dict(row,code="def test_other(): pass"))
    with pytest.raises(InvalidCache,match="checksum"):
        archive.recover(1,row["observed"]+1)

def test_partial(tmp_path):
    archive=Archive(tmp_path,"c"*32)
    snap=SuiteSnapshots(archive)
    snap.observe("def test_bad(")
    snap.observe("def not_a_test(): pass")
    assert archive.recover(1,10**20) is None
