"""Development-only source and coverage heuristic, not a dynamic clipping measurement."""
import ast

def interior_hint(source, covered):
    names=[]
    for fn in ast.parse(source).body:
        if not isinstance(fn,ast.FunctionDef) or fn.name.startswith("_"):
            continue
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and n.lineno in covered]
        if not any(isinstance(n.func,ast.Attribute) and n.func.attr in ("conj","conjugate") for n in calls):
            continue
        if any(isinstance(n.func,ast.Name) and n.func.id=="max" and len(n.args)==2 and
               any(isinstance(x,ast.Constant) and x.value==0 for x in n.args) for n in calls):
            names.append(fn.name)
    if not names:return ""
    return ("For "+", ".join(names)+" the executed code contains conjugation and a zero floor. "
            "Prioritize a quantitative test with a deterministic genuinely complex mixed density "
            "matrix and a nontrivial relative phase. Choose a physically valid analytic family "
            "with a known strictly positive interior result, independently justify the expected "
            "value and assert that it is interior. Avoid copying the implementation or relying "
            "on a random state whose answer may be clipped to zero.")
