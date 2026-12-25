"""AST line-range extraction and text helpers for the tbci Python layer build."""
import ast
import os

SRC = r"F:\topica-main\python\topica"
DST = r"F:\pytbci\python\tbci"


def _lines(rel):
    return open(os.path.join(SRC, rel), encoding="utf-8").read().splitlines()


def spans(rel, names, *, include_assign=True):
    """Return text segments for top-level defs/classes/assignments named in names."""
    lines = _lines(rel)
    tree = ast.parse("\n".join(lines))
    found = {}
    for node in tree.body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nm = node.name
        elif include_assign and isinstance(node, ast.Assign):
            tgts = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if len(tgts) == 1:
                nm = tgts[0]
        elif include_assign and isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            nm = node.target.id
        if nm in names and nm not in found:
            start = node.lineno
            if getattr(node, "decorator_list", None):
                start = min(d.lineno for d in node.decorator_list)
            found[nm] = "\n".join(lines[start - 1:node.end_lineno])
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit("missing in %s: %s" % (rel, missing))
    return [found[n] for n in names]


def text(rel, names, **kw):
    return "\n\n\n".join(spans(rel, names, **kw))


def write(sub, content):
    p = os.path.join(DST, sub)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    print("wrote", sub, len(content.splitlines()), "lines")


def compile_all():
    import py_compile
    bad = []
    for root, dirs, files in os.walk(DST):
        for fn in files:
            if fn.endswith(".py"):
                p = os.path.join(root, fn)
                try:
                    py_compile.compile(p, doraise=True)
                except Exception as e:
                    bad.append((p, str(e)))
    return bad