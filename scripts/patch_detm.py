p = r"F:\pytbci\src\python\detm.rs"
s = open(p, encoding="utf-8").read()
s = s.replace("use super::*;\n", "use super::*;\nuse crate::detm;\n", 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)
