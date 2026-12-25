import re, json, sys

SRC = r"F:\topica-main\src\python\mod.rs"
OUT_INDEX = r"F:\pytbci\scripts\_mod_items.json"

# --- tokenizer-aware scanner: returns line-start depths and positions ---
def scan(text):
    n = len(text)
    i = 0
    depth = 0
    line_starts = [0]
    for k, ch in enumerate(text):
        if ch == "\n":
            line_starts.append(k + 1)
    depth_at_line = {}
    li = 0
    state = "normal"  # normal, block, str, rawstr, chr
    raw_hashes = 0
    while i < n:
        ch = text[i]
        if ch == "\n":
            li += 1
            depth_at_line[li] = depth
        if state == "normal":
            if text.startswith("//", i):
                j = text.find("\n", i)
                if j == -1:
                    break
                i = j
                continue
            if text.startswith("/*", i):
                state = "block"
                depth_comment = 1
                i += 2
                # block comments tracked separately below
                # fallthrough to loop with state block
                continue
            if ch == '"':
                state = "str"
                i += 1
                continue
            if ch == "r" and i + 1 < n and (text[i + 1] == '"' or text[i + 1] == '#'):
                m = re.match(r'r(#*)"', text[i:])
                if m:
                    raw_hashes = len(m.group(1))
                    state = "rawstr"
                    i += m.end()
                    continue
            if ch == "'":
                # char literal or lifetime
                m = re.match(r"'(\\u\{[0-9a-fA-F]+\}|\\.|[^'\\])'", text[i:])
                if m:
                    i += m.end()
                    continue
                i += 1
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        elif state == "block":
            if text.startswith("/*", i):
                depth_comment += 1
                i += 2
            elif text.startswith("*/", i):
                depth_comment -= 1
                i += 2
                if depth_comment == 0:
                    state = "normal"
            else:
                i += 1
        elif state == "str":
            if ch == "\\":
                if i + 1 < n and text[i + 1] == "\n":
                    i += 1
                    continue
                i += 2
                continue
            if ch == '"':
                state = "normal"
            i += 1
        elif state == "rawstr":
            if ch == '"' and text[i + 1:i + 1 + raw_hashes] == "#" * raw_hashes:
                i += 1 + raw_hashes
                state = "normal"
                continue
            i += 1
    return line_starts, depth_at_line


def strip_comments_strings(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("//", i):
            j = s.find("\n", i)
            if j == -1:
                break
            i = j
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j == -1 else j + 2
            continue
        ch = s[i]
        if ch == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\":
                    j += 1
                j += 1
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


ATTR_RE = re.compile(r"^(#\[|///|//!)")
ITEM_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?(?:const\s+)?(?:async\s+)?"
    r"(fn|struct|enum|union|impl|trait|mod|const|static|type|use|macro_rules!)\b"
)


def item_name(kind, header):
    if kind == "impl":
        h = re.sub(r"^impl\s*<[^>]*>", "impl", header)
        h = re.sub(r"\s+where.*", "", h)
        h = h.split("{")[0].strip()
        if " for " in h:
            name = h.split(" for ")[-1].strip()
        else:
            name = h[len("impl"):].strip()
        name = name.split("<")[0].strip()
        return name
    if kind == "macro_rules!":
        m = re.search(r"macro_rules!\s+([A-Za-z0-9_]+)", header)
        return m.group(1) if m else "?"
    m = re.search(r"\b" + re.escape(kind) + r"\s+([A-Za-z_][A-Za-z0-9_]*)", header)
    return m.group(1) if m else "?"


def main():
    text = open(SRC, encoding="utf-8").read()
    line_starts, depth_at_line = scan(text)
    lines = text.splitlines()
    n = len(lines)
    def line_text(i):
        return text[line_starts[i]:line_starts[i + 1] - 1] if i + 1 < len(line_starts) else text[line_starts[i]:]
    items = []
    i = 0
    while i < n:
        lt = lines[i]
        if depth_at_line.get(i, 0) == 0 and ATTR_RE.match(lt):
            # look ahead for real item line
            j = i
            while j < n and ATTR_RE.match(lines[j]) and depth_at_line.get(j, 0) == 0:
                j += 1
            if j < n and depth_at_line.get(j, 0) == 0 and ITEM_RE.match(lines[j]):
                # item spans i..end
                k = j
                # for `use ...;` single statement
                if re.match(r"^(pub\s+)?use\b", lines[j]):
                    while k < n and not lines[k].rstrip().endswith(";"):
                        k += 1
                    items.append((i + 1, k + 1, "use", item_name("use", lines[j])))
                    i = k + 1
                    continue
                # find end where depth at next line == 0
                k = j
                opened = False
                while k < n:
                    code = strip_comments_strings(lines[k])
                    if "{" in code:
                        opened = True
                    if opened and depth_at_line.get(k + 1, 0) == 0:
                        break
                    if (not opened) and k > j and depth_at_line.get(k + 1, 0) == 0 and code.rstrip().endswith(";"):
                        break
                    if (not opened) and k == j and code.rstrip().endswith(";"):
                        break
                    k += 1
                if k >= n:
                    k = n - 1
                items.append((i + 1, k + 1, ITEM_RE.match(lines[j]).group(1), item_name(ITEM_RE.match(lines[j]).group(1), lines[j])))
                i = k + 1
                continue
        # top-level plain line item without attrs
        if depth_at_line.get(i, 0) == 0:
            m = ITEM_RE.match(lt)
            if m:
                j = i
                if m.group(1) == "use":
                    k = j
                    while k < n and not lines[k].rstrip().endswith(";"):
                        k += 1
                    items.append((i + 1, k + 1, "use", item_name("use", lt)))
                    i = k + 1
                    continue
                k = j
                opened = False
                while k < n:
                    code = strip_comments_strings(lines[k])
                    if "{" in code:
                        opened = True
                    if opened and depth_at_line.get(k + 1, 0) == 0:
                        break
                    if (not opened) and k > j and depth_at_line.get(k + 1, 0) == 0 and code.rstrip().endswith(";"):
                        break
                    if (not opened) and k == j and code.rstrip().endswith(";"):
                        break
                    k += 1
                if k >= n:
                    k = n - 1
                items.append((i + 1, k + 1, m.group(1), item_name(m.group(1), lt)))
                i = k + 1
                continue
        i += 1
    out = []
    for s, e, kind, name in items:
        body = "\n".join(lines[s - 1:e])
        out.append({"start": s, "end": e, "kind": kind, "name": name})
    json.dump({"items": out, "total_lines": n}, open(OUT_INDEX, "w", encoding="utf-8"), indent=0)
    print("items", len(out))
    for it in out:
        if it["kind"] not in ("use",):
            print(it["start"], it["end"], it["kind"], it["name"])


if __name__ == "__main__":
    main()