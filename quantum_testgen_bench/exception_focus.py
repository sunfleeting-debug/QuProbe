"""Development-only uncovered exception guards, independent of mutation data."""
import ast


def exception_hint(source, covered, limit=4):
    lines = []
    for fn in ast.parse(source).body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_"):
            continue
        for node in fn.body:
            if not isinstance(node, ast.If) or not node.body:
                continue
            exc = node.body[0]
            if not isinstance(exc, ast.Raise) or exc.lineno in covered or not exc.exc:
                continue
            if node.lineno not in covered:
                continue
            error = exc.exc.func if isinstance(exc.exc, ast.Call) else exc.exc
            lines.append(f"{fn.name} L{exc.lineno}: {ast.unparse(node.test)[:180]} -> {ast.unparse(error)[:60]}")
    if not lines:
        return ""
    return ("Prioritize these executed guards whose raise paths were missed. "
            "For each reachable case, use the public API, violate one precondition at a time, "
            "keep all other inputs valid and assert the specific exception. Independently "
            "verify the triggering property of the input before calling the API. "
            "For spectral conditions use diagonal matrices with explicitly chosen eigenvalues. "
            "No mocking, patching or changing tolerances to force a branch.\n"
            + "\n".join(lines[:limit]))

def diagnostic_hint(source, covered, limit=4):
    """Point out executed, computed diagnostics without providing expected values."""
    sites=[]
    for fn in ast.parse(source).body:
        if not isinstance(fn,ast.FunctionDef) or fn.name.startswith("_"):
            continue
        for node in fn.body:
            if not isinstance(node,ast.If) or not node.body:
                continue
            exc=node.body[0]
            if not isinstance(exc,ast.Raise) or exc.lineno not in covered:
                continue
            if not isinstance(exc.exc,ast.Call) or not exc.exc.args:
                continue
            msg=exc.exc.args[0]
            if not isinstance(msg,ast.JoinedStr):
                continue
            fields=[x.value for x in msg.values if isinstance(x,ast.FormattedValue)]
            if not any(isinstance(x,ast.BinOp) for field in fields for x in ast.walk(field)):
                continue
            sites.append(f"{fn.name} L{exc.lineno} ({ast.unparse(exc.exc.func)})")
    if not sites or limit<=0:
        return ""
    return ("These executed exception paths report computed values. When their meaning "
            "is supported by the API contract, independently derive the expected and actual "
            "dimensions or bounds from a simple invalid input. Check their numeric meaning "
            "without pinning the whole message, punctuation, or whitespace. Skip unstable "
            "implementation details. Do not duplicate existing value checks.\n"+"\n".join(sites[:limit]))
