import re
root = r"F:\pytbci\src\python"
for fn in ["corpus.rs", "scholar.rs", "topics_over_time.rs"]:
    p = root + "\\" + fn
    s = open(p, encoding="utf-8").read()
    s = s.replace('module = "topica"', 'module = "tbci"')
    s = s.replace('import_bound("topica")', 'import_bound("tbci")')
    s = s.replace("topica.", "tbci.")
    s = s.replace("topica\\", "tbci\\")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print(fn, "topica left:", len(re.findall(r"topica", s, re.I)))
