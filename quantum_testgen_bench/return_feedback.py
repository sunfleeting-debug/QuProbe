"""Optional development-only feedback, based exclusively on runtime observations."""
from collections import defaultdict
from return_probe import verdict


def groups(rows):
    by_key=defaultdict(list)
    for r in rows:
        by_key[r['api'],tuple(r['inputs'])].append(r)
    return {k:verdict(v) for k,v in by_key.items()}


def build_feedback(rows):
    alerts=[]
    for (api,sig),result in sorted(groups(rows).items()):
        if result=='flag':
            alerts.append(f"- {api} ({', '.join(sig) or 'unspecified'})")
    if not alerts:return ''
    return ("Additional observed return-value gaps in the current tests. "
            "Only metadata, finiteness, self-comparisons or discarded comparisons were observed for these inputs. "
            "Keep representation checks and add a separate numerical test when the API promises values. "
            "Use a contract-safe independent reference or relation. For batched APIs, check each distinct sample "
            "against its individual result with the corresponding parameters. 'imag' indicates a nonzero imaginary component.\n"
            +"\n".join(alerts[:4]))
