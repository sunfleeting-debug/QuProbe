"""Opt-in comparison evidence for calls in a temporary pytest copy."""
import ast

def evidence(row):
    uses=set(row['uses'])-{'alias'}
    if row['status']=='direct':return 'direct'
    if row['length'] and len(row['indices'])==row['length']:return 'all_indices'
    if 'derived' in uses:return 'derived'
    if row['indices']:return 'partial'
    if 'type_contract' in uses and uses <= {'metadata','type_contract'}:return 'type_contract'
    if uses=={'discarded'}:return 'discarded'
    if uses=={'metadata'}:return 'metadata'
    return row['status']

def verdict(rows):
    kinds={evidence(r) for r in rows}
    if kinds & {'direct','all_indices','derived'}:return 'comparison'
    if kinds and kinds <= {'metadata','discarded'}:
        if any(r.get('signals') or 'discarded' in r['uses'] or 'signals' not in r for r in rows):
            return 'flag'
        return 'representation'
    if kinds=={'type_contract'}:return 'type_contract'
    return 'unknown'

HELPERS = """
import numpy as _qo_np
_qo_rows = []
_qo_values = {}

def _qo_reset():
    _qo_values.clear()

def _qo_signature(x):
    try:
        cls=type(x)
        if cls.__module__.startswith('qutip.') and cls.__name__=='Qobj':
            if x.shape[0]*x.shape[1]>16384:return 'unknown'
            x=x.full()
        elif cls.__module__.startswith('qiskit.') and cls.__name__ in ('Statevector','DensityMatrix','Operator'):
            x=x.data
        elif type(x) in (list,tuple) and x and len(x)<=64 and all(type(z) is _qo_np.ndarray for z in x):
            return 'seq('+','.join(sorted(set(_qo_signature(z) for z in x)))+')'
        if type(x) is not _qo_np.ndarray or x.size>16384 or x.dtype.kind not in 'iufc' or not x.size:
            return 'unknown'
        if not _qo_np.isfinite(x).all():return 'unknown'
        return str(x.ndim)+'D-'+('imag' if _qo_np.any(x.imag!=0) else 'real')
    except Exception:
        return 'unknown'

def _qo_track(fn, site, name, /, *args, **kwargs):
    sig=[_qo_signature(x) for x in args]
    sig.extend(k+'='+_qo_signature(v) for k,v in sorted(kwargs.items()))
    obj=fn(*args,**kwargs)
    seq=type(obj) is list and 0<len(obj)<=256 and all(type(v) is _qo_np.ndarray or isinstance(v,(int,float,complex,_qo_np.number)) and not isinstance(v,bool) for v in obj)
    if seq or (isinstance(obj,(int,float,complex,_qo_np.number)) and not isinstance(obj,bool)) or type(obj) is _qo_np.ndarray:
        row = dict(api=name,line=site//100000,column=site%100000,kind='list' if seq else 'array' if type(obj) is _qo_np.ndarray else 'scalar',status='unobserved')
        row.update(inputs=sig,uses=[],signals=[],indices=[],length=len(obj) if seq or type(obj) is _qo_np.ndarray and obj.ndim else 0)
        _qo_rows.append(row)
        _qo_values[site]=(obj,[(row,None)])
    else:
        _qo_values.pop(site,None)
    return obj

def _qo_refs(obj,site):
    for key in (site if isinstance(site,tuple) else (site,)):
        pair=_qo_values.get(key)
        if pair is not None and pair[0] is obj:
            yield from pair[1]

def _qo_items(obj,site,key):
    refs=list(_qo_refs(obj,site))
    if type(obj) is not list or not refs:return obj
    def items():
        for index,item in enumerate(obj):
            _qo_values[key]=(item,[(row,index) for row,_ in refs])
            yield item
    return items()

def _qo_bind(obj,key,sources):
    refs=[]
    seen=set()
    for site in sources:
        pair=_qo_values.get(site)
        if pair:
            for row,idx in pair[1]:
                tag=(id(row),idx)
                if tag not in seen:
                    refs.append((row,idx))
                    seen.add(tag)
    _qo_values[key]=(obj,refs)
    return obj

def _qo_use(obj, site, kind):
    for row,index in _qo_refs(obj,site):
        if index is not None and kind in ('direct','derived'):
            if index not in row['indices']:row['indices'].append(index)
        use='indirect' if index is not None else kind
        if use in ('self_check','finite'):
            if use not in row['signals']:row['signals'].append(use)
            use='metadata'
        if use not in row['uses']:row['uses'].append(use)
        if row['status']!='direct':row['status']='direct' if use=='direct' else 'indirect'
    return obj

def _qo_slice(obj,index,site):
    value=obj[index]
    for row,outer in _qo_refs(obj,site):
        if outer is None and (type(obj) is list or type(obj) is _qo_np.ndarray and obj.ndim) and type(index) is int:
            idx=index%len(obj)
            if idx not in row['indices']:row['indices'].append(idx)
    return value
"""

def instrument(code,source,module):
    names={f.name for f in ast.parse(source).body if isinstance(f,ast.FunctionDef)}
    tree=ast.parse(code)
    imports={a.asname or a.name:a.name for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)
             and (n.module==module or (n.module or '').split('.')[0]==module.split('.')[0])
             for a in n.names if a.name in names}
    modules={a.asname or a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n,ast.Import)
             for a in n.names if a.name.split('.')[0]==module.split('.')[0]}
    modules.update(a.asname or a.name for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)
                   for a in n.names if f"{n.module}.{a.name}"==module)
    parents={child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    class Visitor(ast.NodeTransformer):
        transforms={'np.asarray','np.array','list','np.max','abs','np.abs','np.linalg.norm','np.sum','np.real','float','np.trace'}
        def visit_FunctionDef(self,n):
            if not n.name.startswith('test') or isinstance(parents.get(n),ast.FunctionDef):return n
            self.bindings={}
            self.sources={}
            self.mode={}
            for stmt in n.body:self.visit(stmt)
            return n
        def visit_ClassDef(self,n):
            for stmt in n.body:
                if isinstance(stmt,ast.FunctionDef):self.visit(stmt)
            return n
        def api(self,f):
            if isinstance(f,ast.Name):return imports.get(f.id)
            if isinstance(f,ast.Attribute) and f.attr in names and ast.unparse(f).split('.')[0] in modules:return f.attr
        def visit_If(self,n):
            n.test=self.visit(n.test)
            before=self.bindings.copy()
            for stmt in n.body:self.visit(stmt)
            yes=self.bindings
            self.bindings=before
            for stmt in n.orelse:self.visit(stmt)
            for key,site in yes.items():
                other=self.bindings.get(key)
                if other is None or other==site:
                    self.bindings[key]=site
                else:
                    self.bindings[key]=tuple(dict.fromkeys(
                        (site if isinstance(site,tuple) else (site,))+
                        (other if isinstance(other,tuple) else (other,))))
            return n
        def visit_For(self,n):
            iterator=n.iter
            targets={v.id for v in ast.walk(n.target) if isinstance(v,ast.Name)}
            items={}
            if (isinstance(iterator,ast.Call) and ast.unparse(iterator.func)=='zip'
                    and isinstance(n.target,ast.Tuple) and len(iterator.args)==len(n.target.elts)):
                for i,(arg,t) in enumerate(zip(iterator.args,n.target.elts)):
                    if isinstance(t,ast.Name) and isinstance(arg,ast.Name) and arg.id in self.bindings:
                        site=self.bindings[arg.id]
                        key=-(t.lineno*100000+t.col_offset)
                        items[t.id]=key
                        self.sources[key]=self.origins(arg)
                        iterator.args[i]=ast.Call(ast.Name('_qo_items',ast.Load()),[arg,ast.Constant(site),ast.Constant(key)],[])
            n.iter=self.visit(iterator)
            for name in targets:self.bindings.pop(name,None)
            self.bindings.update(items)
            for stmt in n.body:self.visit(stmt)
            for name in targets:self.bindings.pop(name,None)
            for stmt in n.orelse:self.visit(stmt)
            return n
        def dependencies(self,v):
            if isinstance(v,ast.Name):
                site=self.bindings.get(v.id)
                return {site} if isinstance(site,int) else set()
            if isinstance(v,ast.BinOp) and isinstance(v.op,(ast.Add,ast.Sub,ast.Mult,ast.Div,ast.MatMult)):
                left,right=self.dependencies(v.left),self.dependencies(v.right)
                if left & right or self.overlap(v.left,v.right):return set()
                return left | right
            if isinstance(v,ast.Call):
                if self.api(v.func):return {v.lineno*100000+v.col_offset}
                if ast.unparse(v.func) in self.transforms and v.args:return self.dependencies(v.args[0])
            return set()
        def visit_Assign(self,n):
            name=self.api(n.value.func) if isinstance(n.value,ast.Call) else None
            alias=self.bindings.get(n.value.id) if isinstance(n.value,ast.Name) else None
            site=n.value.lineno*100000+n.value.col_offset
            deps=self.dependencies(n.value) if not (name or alias) else set()
            if alias:self.mode[n.value]='alias'
            self.generic_visit(n)
            if deps:
                alias=-site
                self.sources[alias]=set().union(*(self.sources.get(x,{x}) for x in deps))
                n.value=ast.Call(ast.Name('_qo_bind',ast.Load()),[n.value,ast.Constant(alias),ast.Constant(tuple(sorted(deps)))],[])
            for t in n.targets:
                for var in ast.walk(t):
                    if isinstance(var,ast.Name) and isinstance(var.ctx,ast.Store):self.bindings.pop(var.id,None)
                if isinstance(t,ast.Name):
                    if name or alias:self.bindings[t.id]=site if name else alias
            return n
        def visit_Assert(self,n):
            t=n.test
            if isinstance(t,ast.Call) and ast.unparse(t.func)=='isinstance' and t.args:
                target=t.args[0]
                if isinstance(target,ast.Subscript):target=target.value
                self.mode[target]='type_contract'
            if isinstance(t,ast.Compare) and isinstance(t.left,ast.Call) and ast.unparse(t.left.func)=='type' and t.left.args and isinstance(t.ops[0],(ast.Is,ast.Eq)):
                self.mode[t.left.args[0]]='type_contract'
            if isinstance(t,ast.Call) and ast.unparse(t.func) in ('np.all','numpy.all') and t.args:
                t=t.args[0]
            if isinstance(t,ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],(ast.Lt,ast.LtE)):
                if any(isinstance(v,ast.BinOp) and isinstance(v.op,ast.Sub) for v in ast.walk(t.left)) and not self.reused(t.left):
                    self.derived(t.left)
            if (isinstance(t,ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],ast.IsNot)
                    and isinstance(t.comparators[0],ast.Constant) and t.comparators[0].value is None):
                self.mode[t.left]='metadata'
            if isinstance(t,ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],ast.Eq):
                self.mark(t.left,t.comparators[0])
            if isinstance(t,ast.Call) and ast.unparse(t.func) in ('np.isclose','numpy.isclose','np.allclose','numpy.allclose') and len(t.args)>=2:
                self.mark(*t.args[:2])
            return self.generic_visit(n)
        def origins(self,node):
            result=set()
            for v in ast.walk(node):
                if isinstance(v,ast.Name) and v.id in self.bindings:
                    site=self.bindings[v.id]
                    for key in (site if isinstance(site,tuple) else (site,)):
                        result.update(self.sources.get(key,{key}))
            return result
        def overlap(self,a,b):
            return bool(self.origins(a) & self.origins(b))
        def reused(self,node):
            return any(isinstance(v,ast.BinOp) and self.overlap(v.left,v.right) for v in ast.walk(node))
        def derived(self,node):
            if isinstance(node,ast.Name) and node.id in self.bindings:
                self.mode[node]='derived'
            elif isinstance(node,ast.BinOp):
                self.derived(node.left)
                self.derived(node.right)
            elif isinstance(node,ast.Call):
                if self.api(node.func):
                    self.mode[node]='derived'
                elif ast.unparse(node.func) in self.transforms and node.args:
                    self.derived(node.args[0])
        def mark(self,a,b):
            def inner(v):
                if isinstance(v,ast.Call) and ast.unparse(v.func)=='pytest.approx' and v.args:return v.args[0]
                return v
            a,b=inner(a),inner(b)
            if (isinstance(a,ast.Name) and isinstance(b,ast.Name) and a.id in self.bindings
                    and self.bindings[a.id]==self.bindings.get(b.id)):
                self.mode[a]=self.mode[b]='self_check'
                return
            if isinstance(a,ast.Name) and isinstance(b,ast.Name) and a.id==b.id:
                self.mode[a]=self.mode[b]='self_check'
                return
            if self.overlap(a,b) or self.reused(a) or self.reused(b):return
            if (isinstance(a,ast.Subscript) and isinstance(b,ast.Subscript)
                    and isinstance(a.value,ast.Name) and isinstance(b.value,ast.Name)
                    and self.bindings.get(a.value.id)==self.bindings.get(b.value.id)
                    and ast.dump(a.slice)==ast.dump(b.slice)):
                return
            for x,y in ((a,b),(b,a)):
                if isinstance(x,ast.Name) and x.id in self.bindings:
                    if any(isinstance(z,ast.Name) and self.bindings.get(z.id)==self.bindings[x.id] for z in ast.walk(y)):continue
                if isinstance(y,ast.Constant) and type(y.value) not in (int,float,complex):continue
                if isinstance(y,ast.Call) and ast.unparse(y.func).split('.')[-1] in ('isfinite','isnan','isinf','len','type','isinstance'):continue
                if isinstance(x,ast.BinOp) or (isinstance(x,ast.Call) and not self.api(x.func)):
                    self.derived(x)
                else:
                    self.mode[x]='direct'
        def visit_Subscript(self,n):
            if (n in self.mode and isinstance(n.value,ast.Name) and n.value.id in self.bindings
                    and not isinstance(n.slice,(ast.Slice,ast.Tuple))):
                site=self.bindings[n.value.id]
                return ast.Call(ast.Name('_qo_slice',ast.Load()),[self.visit(n.value),self.visit(n.slice),ast.Constant(site)],[])
            return self.generic_visit(n)
        def wrap(self,node,site,mode):
            return ast.Call(ast.Name('_qo_use',ast.Load()),[node,ast.Constant(site),ast.Constant(mode)],[])
        def visit_Name(self,n):
            if isinstance(n.ctx,ast.Load) and n.id in self.bindings:
                parent=parents.get(n)
                kind='indirect'
                if isinstance(parent,ast.Attribute) and parent.attr in ('shape','size','ndim','dtype'):
                    kind='metadata'
                if isinstance(parent,ast.Call) and ast.unparse(parent.func) in ('len','type','isinstance','np.isscalar','np.isfinite','np.isnan','np.isinf'):
                    kind='metadata'
                if isinstance(parent,ast.Call) and ast.unparse(parent.func) in ('np.isfinite','np.isnan','np.isinf'):
                    kind='finite'
                if isinstance(parent,ast.Call) and ast.unparse(parent.func)=='getattr' and len(parent.args)>1 and isinstance(parent.args[1],ast.Constant) and parent.args[1].value in ('shape','dtype','size','ndim'):
                    kind='metadata'
                if isinstance(parent,ast.Call) and ast.unparse(parent.func) in ('np.asarray','numpy.asarray'):
                    outer=parents.get(parent)
                    if isinstance(outer,ast.Attribute) and outer.attr in ('shape','size','ndim','dtype'):
                        kind='metadata'
                    if isinstance(outer,ast.Call) and ast.unparse(outer.func) in ('np.isfinite','np.isnan','np.isinf'):
                        kind='finite'
                site=self.bindings[n.id]
                kind=self.mode.get(n,kind)
                if kind=='direct' and any(k<0 for k in (site if isinstance(site,tuple) else (site,))):
                    kind='derived'
                return self.wrap(n,site,kind)
            return n
        def visit_Call(self,n):
            name=self.api(n.func)
            if isinstance(parents.get(n),ast.Expr) and ast.unparse(n.func) in ('np.isclose','np.allclose','numpy.isclose','numpy.allclose'):
                for arg in n.args[:2]:
                    self.mode[arg]='discarded'
            if ast.unparse(n.func) in ('np.testing.assert_allclose','np.testing.assert_array_equal','numpy.testing.assert_allclose','numpy.testing.assert_array_equal','np.testing.assert_array_almost_equal','numpy.testing.assert_array_almost_equal','np.testing.assert_almost_equal','numpy.testing.assert_almost_equal'):
                kw={k.arg:k.value for k in n.keywords}
                a=n.args[0] if n.args else kw.get('actual',kw.get('x'))
                b=n.args[1] if len(n.args)>1 else kw.get('desired',kw.get('y'))
                if a and b:self.mark(a,b)
            self.generic_visit(n)
            if not name:return n
            site=n.lineno*100000+n.col_offset
            node=ast.Call(ast.Name('_qo_track',ast.Load()),[n.func,ast.Constant(site),ast.Constant(name),*n.args],n.keywords)
            if n in self.mode:return self.wrap(node,site,self.mode[n])
            if not isinstance(parents.get(n),(ast.Assign,ast.Expr)):
                return self.wrap(node,site,'indirect')
            return node
    v=Visitor()
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)):v.visit(node)
    idx=0
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='__future__' or idx==0 and isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant):idx+=1
        else:break
    tree.body[idx:idx]=ast.parse(HELPERS).body
    return ast.unparse(ast.fix_missing_locations(tree))

