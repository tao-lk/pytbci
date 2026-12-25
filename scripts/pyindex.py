import ast, sys, os
root = sys.argv[1]
for fn in sys.argv[2:]:
    p = os.path.join(root, fn)
    src = open(p, encoding="utf-8").read()
    t = ast.parse(src)
    print("=====", fn, len(src.splitlines()))
    for node in t.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            print(f"  {node.lineno}-{node.end_lineno} {type(node).__name__.replace('Def','')} {node.name}")
        elif isinstance(node, ast.Assign):
            names = [getattr(x,'id',None) for x in node.targets]
            print(f"  {node.lineno}-{node.end_lineno} ASSIGN {names}")
        elif isinstance(node, ast.ImportFrom):
            print(f"  {node.lineno} IMPORT from {'.'*node.level}{node.module} {[a.name for a in node.names][:12]}")
        elif isinstance(node, ast.Import):
            print(f"  {node.lineno} IMPORT {[a.name for a in node.names]}")
