"""Opt-in development rewrite for literal dimension tuples in exception checks."""
import ast
import re

def robust_dimensions(source):
    tree=ast.parse(source)
    edits=[]
    lines=source.encode().splitlines(keepends=True)
    offsets=[0]
    for line in lines:
        offsets.append(offsets[-1]+len(line))
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or not fn.name.startswith("test_"):
            continue
        if any(isinstance(n,ast.Name) and n.id in {"str","__import__"} and isinstance(n.ctx,ast.Store) for n in ast.walk(fn)):
            continue
        for i,w in enumerate(fn.body):
            if not (isinstance(w,ast.With) and len(w.items)==1):
                continue
            item=w.items[0]
            call=item.context_expr
            if not (isinstance(call,ast.Call) and ast.unparse(call.func)=="pytest.raises" and isinstance(item.optional_vars,ast.Name)):
                continue
            var=item.optional_vars.id
            for stmt in fn.body[i+1:]:
                if not isinstance(stmt,ast.Assert):
                    break
                node=stmt.test
                if not (isinstance(node,ast.Compare) and len(node.ops)==1 and isinstance(node.ops[0],ast.In)
                        and isinstance(node.left,ast.Constant) and isinstance(node.left.value,str)
                        and ast.unparse(node.comparators[0])==f"str({var}.value)"):
                    break
                match=re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)",node.left.value)
                if not match:
                    break
                x,y=match.groups()
                pattern=rf"\(\s*{x}\s*,\s*{y}\s*\)"
                expr=f"__import__('re').search({pattern!r}, str({var}.value)) is not None"
                edits.append((offsets[node.lineno-1]+node.col_offset,offsets[node.end_lineno-1]+node.end_col_offset,expr.encode()))
    result=source.encode()
    for a,b,v in sorted(edits,reverse=True):
        result=result[:a]+v+result[b:]
    compile(result,"<dimension-checks>","exec")
    return result.decode(),len(edits)
