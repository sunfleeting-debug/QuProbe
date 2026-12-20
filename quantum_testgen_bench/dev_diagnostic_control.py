"""Post-hoc development control. No provider access or writes into original runs."""
from fair_dev400 import ROOT,read,FULL
from exp2_run_store import atomic_json,require
from pathlib import Path
import time,hashlib
import run_exp2_eval as r
from exp2_grading import grade_test_suite

CONTROL=r'''
import re as _dimension_re

@pytest.mark.parametrize("convert", [choi_to_kraus, choi_to_superoperator])
def test_dimension_diagnostic_control(convert):
    bad = np.eye(5)
    with pytest.raises(ValueError) as err:
        convert(bad)
    pairs = _dimension_re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", str(err.value))
    assert [tuple(map(int, pair)) for pair in pairs] == [(4, 4), bad.shape]
'''
def main():
    out=ROOT/time.strftime("dev_control_%Y%m%d_%H%M%S")
    out.mkdir()
    print(out,flush=True)
    for stamp in ("213453","211343","212312","214758"):
        d=ROOT/("live400_20261218_"+stamp)/FULL
        m=read(d/"inputs/exp2_manifest.json")["quantum_modules"][0]
        mi=m["module_import"]
        if stamp=="213453":
            code=(d/"runs"/FULL/(mi+".py")).read_text(encoding="utf8")
            candidate=code+"\n"+CONTROL
            (out/"candidate.py").write_text(candidate,encoding="utf8")
            raw=read(d/"inputs/exp2_frozen_mutants.json")[mi]
            g=grade_test_suite(candidate,m,[r.MutantSpec(**x) for x in raw])
            print(g["sandbox"]["verdict"],g["mutation"]["killed_total"],flush=True)
            atomic_json(out/"control.json",g)
        base=read(d/"runs/BASE"/(mi+".generated.json"))
        rows=[]
        for _ in range(2):
            start=time.perf_counter()
            merged=r._strict_merge(base["base_state"]["accepted_snippets"],Path(m["module_path"]),Path(m["target_python"]))
            rows.append(dict(seconds=round(time.perf_counter()-start,3),sha=hashlib.sha256(merged.encode()).hexdigest(),same=merged==base["codes"]["BASE"]))
        print(mi,[(x["seconds"],x["same"]) for x in rows],flush=True)
        atomic_json(out/(mi+".json"),rows)
if __name__=="__main__":main()
