import re
def extract_fn(path, name):
    lines = open(path, encoding="utf-8").read().splitlines()
    for i,l in enumerate(lines):
        if re.match(r"^(pub\s+)?fn\s+" + name + r"\b", l):
            # brace count to end
            depth=0; started=False
            for k in range(i, len(lines)):
                t = re.sub(r"//.*$", "", lines[k])
                t = re.sub(r'"(\\.|[^"\\])*"', '""', t)
                for ch in t:
                    if ch=="{": depth+=1; started=True
                    elif ch=="}": depth-=1
                if started and depth==0:
                    return "\n".join(lines[i:k+1])
    raise SystemExit("not found " + name + " in " + path)

cpath = r"F:\topica-main\src\coherence.rs"
hpath = r"F:\topica-main\src\hdp.rs"
coh = ["pub const SENTINEL: u32 = u32::MAX;"]
for fn in ["merged_starts","interval_len","intersect_len","cooccurrence"]:
    coh.append(extract_fn(cpath, fn))
coh_mod = "mod coh {\n    use super::HashMap;\n\n" + "\n\n".join(coh) + "\n}\n"
hdp_parts = [extract_fn(hpath, "sample_normal"), extract_fn(hpath, "sample_gamma")]
hdp_mod = "mod hdp {\n    use rand::Rng;\n\n" + "\n\n".join(hdp_parts) + "\n}\n"
open(r"F:\pytbci\scripts\_coh_mod.rs","w",encoding="utf-8",newline="\n").write(coh_mod)
open(r"F:\pytbci\scripts\_hdp_mod.rs","w",encoding="utf-8",newline="\n").write(hdp_mod)
print(coh_mod[:300]); print("..."); print(hdp_mod[:300])
