"""Optional development hint. A satisfied PCV does not certify oracle strength."""
import re

def phase_hint(trace):
    if trace.get("error") or trace.get("failed") or not trace.get("passed"):
        return ""
    for site in trace.get("obligations", []):
        if site.get("family") != "PCV" or site.get("status") != "SATISFIED":
            continue
        expr = site.get("snippet", "")
        if re.search(r"global_?phase", expr, re.I):
            continue
        if re.search(r"\b(?:exp|expm)\s*\(", expr) and any(float(v) != 0 for v in re.findall(r"\b(\d+(?:\.\d*)?|\.\d+)[jJ]\b", expr)):
            return ("For an exercised complex exponential with observable relative phase, "
                    "check a signed observable against an independent analytic expectation "
                    "at non-symmetric parameters. For example, use an output projector's "
                    "off-diagonal element or a signed interference observable. Unitarity "
                    "and norms alone cannot distinguish opposite rotations. Respect fixed "
                    "coordinate contracts and ignore global phase only where permitted. "
                    "Keep other planned tests. Skip if no such observable is defined.")
    return ""
