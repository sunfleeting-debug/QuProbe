"""Experimental post-pass. Keep the frozen return_probe.py byte-identical."""
import ast
from return_probe import instrument as original

def instrument(code,source,module):
    tree=ast.parse(original(code,source,module))
    for check in ast.walk(tree):
        if not isinstance(check,ast.Call) or not check.args:continue
        if ast.unparse(check.func) not in ('np.isfinite','np.isnan','np.isinf','numpy.isfinite','numpy.isnan','numpy.isinf'):continue
        item=check.args[0]
        if not isinstance(item,ast.Subscript):continue
        use=item.value
        if not (isinstance(use,ast.Call) and isinstance(use.func,ast.Name) and use.func.id=='_qo_use'
                and len(use.args)==3 and isinstance(use.args[2],ast.Constant) and use.args[2].value=='indirect'):continue
        use.args[2]=ast.Constant('finite')
    return ast.unparse(ast.fix_missing_locations(tree))
