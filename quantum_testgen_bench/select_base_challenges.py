"""Select development challenges using only archived BASE traces."""
from dev_mechanism_replay import ROOT, SRC, read, format_qsemcov_obligations_for_prompt
import sys, hashlib, json

def select(folder):
    rows = []
    for path in sorted((folder / "BASE").glob("*.json")):
        result = read(path)
        if result.get("error") or result.get("failed") or not result.get("passed"):
            raise ValueError(path)
        code = (SRC / "BASE" / (path.stem + ".py")).read_text(encoding="utf8")
        prompt = format_qsemcov_obligations_for_prompt(result, test_code=code, max_items=16)
        sites = []
        for x in result["obligations"]:
            if x["family"] == "TDS":
                if not (x["hit_keys"] and x["missed_keys"]):
                    continue
            elif x["status"] != "COLLAPSED":
                continue
            sites.append([x["family"], x["lineno"], x.get("missed_keys", [])])
        if sites:
            rows.append(dict(module=path.stem, sites=sites, feedback_chars=len(prompt),
                             suite_sha256=hashlib.sha256(code.encode()).hexdigest(),
                             feedback_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    return rows

if __name__ == "__main__":
    folder = ROOT / sys.argv[1]
    rows = select(folder)
    with (folder / "base_candidates.json").open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2)
    for row in rows:
        print(row["module"], row["feedback_chars"], row["sites"])
