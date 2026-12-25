import re, sys
p = sys.argv[1]
src = open(p, encoding="utf-8").read()
lines = src.splitlines()
# find top-level items by scanning lines starting at col 0 for keywords
items=[]
i=0
n=len(lines)
while i<n:
    line=lines[i]
    m=re.match(r'^(#\[.*)?', line)
    if re.match(r'^(pub(\([^)]*\))?\s+)?(async\s+)?(fn|struct|enum|impl|trait|mod|const|static|type|use)\b', line) or line.startswith('#[pyclass') or line.startswith('#[pymethods') or line.startswith('#[pyfunction') or line.startswith('#[pymodule') or line.startswith('#[derive'):
        start=i
        # gather attrs
        j=i
        while j<n and (lines[j].startswith('#[') or lines[j].startswith('///') or lines[j].startswith('//')):
            j+=1
        header=lines[j] if j<n else ''
        m2=re.match(r'^(pub(\([^)]*\))?\s+)?(unsafe\s+)?(async\s+)?(fn|struct|enum|impl|trait|mod|const|static|type|use)\s+([A-Za-z0-9_<>:]+)', header)
        name=m2.group(6) if m2 else header[:40]
        # find end via brace counting starting at j, skipping strings crudely
        k=j; depth=0; started=False; end=None
        while k<n:
            s=lines[k]
            # strip line comments and strings crudely
            t=re.sub(r'//.*$','',s)
            t=re.sub(r'"(\\.|[^"\\])*"','""',t)
            for ch in t:
                if ch=='{': depth+=1; started=True
                elif ch=='}':
                    depth-=1
                    if started and depth==0:
                        end=k; break
            if end is not None: break
            k+=1
        if end is None: end=j if ';' in header else j
        kind = header.split()[0] if header else ''
        items.append((start+1,end+1,name,header.strip()[:80]))
        i=end+1
    else:
        i+=1
for s,e,name,h in items:
    print(f"{s}-{e}\t{name}\t{h}")
