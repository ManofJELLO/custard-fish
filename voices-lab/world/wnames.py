# names used in the chain's files that nothing defines, before a long run finds them
import ast,builtins,os,sys; sys.argv=['x']; W=os.path.expanduser('~/.cache/fsc-world/')
from importlib import import_module
for m in('wmake','waway','wlevel','wlevel2','wsteady','wsearch'):
    k=import_module(m); t=ast.parse(open(W+m+'.py').read()); have=set(vars(k))|set(dir(builtins))|{n.id for n in ast.walk(t) if isinstance(n,ast.Name) and not isinstance(n.ctx,ast.Load)}|{a.arg for a in ast.walk(t) if isinstance(a,ast.arg)}|{f.name for f in ast.walk(t) if isinstance(f,ast.FunctionDef)}
    print(m,'missing:',sorted({n.id for n in ast.walk(t) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}-have))
