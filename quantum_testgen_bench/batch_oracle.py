"""Optional observation of direct NumPy batch-gradient comparisons in a test copy."""
import ast

HELPERS = """
import numpy as _qp_np
import weakref as _qp_weak
_qp_refs = []
_qp_rows = []

def _qp_result(fn, name, line, /, *args, **kwargs):
    value = fn(*args, **kwargs)
    if getattr(fn, '__module__', None) == _qp_target and type(value) is _qp_np.ndarray and value.ndim == 3 and value.shape[0] > 1:
        row = dict(api=name, line=line, batch=value.shape[0], compared=[])
        weight = kwargs.get("grad_out", args[2] if len(args)>2 else None)
        if ("vjp" in name.lower() and type(weight) is _qp_np.ndarray
                and weight.shape == (value.shape[0],) and value.shape[1] == value.shape[2]):
            row["vector_weight"] = True
        _qp_rows.append(row)
        _qp_refs.append((_qp_weak.ref(value), row))
    return value

def _qp_check(fn, /, *args, **kwargs):
    result = fn(*args, **kwargs)
    if len(args) < 2 or not any(fn is x for x in (_qp_np.allclose, _qp_np.testing.assert_allclose, _qp_np.testing.assert_array_equal)):
        return result
    if result is not None and not result:
        return result
    for ref, row in _qp_refs:
        arr = ref()
        if arr is None: continue
        for val, other in (args[:2],args[:2][::-1]):
            if type(val) is not _qp_np.ndarray or type(other) is not _qp_np.ndarray or val.shape != other.shape:
                continue
            if not _qp_np.shares_memory(val,arr) or _qp_np.shares_memory(other,arr): continue
            for i in range(len(arr)):
                if val.shape in (arr.shape,arr[i].shape) and _qp_np.shares_memory(val,arr[i]) and i not in row['compared']:
                    row['compared'].append(i)
    return result
"""

def instrument(code, source, module):
    names={n.name for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)
           and any(k in n.name.lower() for k in ('vjp','grad','jacob'))}
    tree=ast.parse(code)
    aliases={a.asname or a.name:a.name for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)
             and n.module==module for a in n.names if a.name in names}
    direct={id(n.test) for n in ast.walk(tree) if isinstance(n,ast.Assert)}
    class Visitor(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            f=node.func
            name=aliases.get(f.id) if isinstance(f,ast.Name) else getattr(f,'attr',None)
            if name in names:
                node.args[:0]=[f,ast.Constant(name),ast.Constant(node.lineno)]
                node.func=ast.Name('_qp_result',ast.Load())
            elif name in ('assert_allclose','assert_array_equal') or (name=='allclose' and id(node) in direct):
                node.args.insert(0,f)
                node.func=ast.Name('_qp_check',ast.Load())
            return node
    Visitor().visit(tree)
    idx=0
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='__future__' or idx==0 and isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant):
            idx+=1
        else: break
    tree.body[idx:idx]=ast.parse('_qp_target='+repr(module)+'\n'+HELPERS).body
    return ast.unparse(ast.fix_missing_locations(tree))

def hint(rows, *, contract=False):
    missing=sorted({r['api'] for r in rows if len(r['compared'])<r['batch']}
                   - {r['api'] for r in rows if len(r['compared'])==r['batch']})
    if not missing:return ''
    targets=sorted({r["api"] for r in rows if r["api"] in missing and r.get("vector_weight")})
    extra=""
    if contract and targets:
        extra=(" Observed vector weights for "+", ".join(targets)+
               ". For a scalar output per sample, use distinct nonzero real upstream weights "
               "of shape (B,), one scalar per separate call. Never pass a stack of matrices as "
               "weights. For density inputs use positive definite complex Gram matrices plus "
               "identity, normalized by trace. Keep batch consistency separate from finite "
               "differences or other complex gradient conventions.")
    return ('No full batch numerical comparison observed for '+', '.join(missing)+
            '. Test distinct complex nondegenerate inputs in a batch. For each index compare the full '
            'returned gradient matrix to a separate unbatched calculation on that sample, using the '
            'matching upstream weight. Check values, not just shape and finiteness.' + extra)
