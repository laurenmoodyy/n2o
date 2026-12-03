import re

FILES = ["n2o_stabilization_burden.py", "n2o_stab_approachB.py", "n2o_stab_timeseries.py"]

def repl(m, line):
    # crude case heuristic: if the line (letters only) is >=70% uppercase,
    # this is a shouted header/title -> match it. Otherwise lowercase prose.
    letters = [c for c in line if c.isalpha()]
    upper_frac = sum(c.isupper() for c in letters) / max(len(letters), 1)
    if upper_frac > 0.7:
        return "REMOVAL BURDEN"
    # sentence-initial (start of docstring line / after ". ") -> capitalise
    start = m.start()
    prefix = line[:start].rstrip()
    if prefix == "" or prefix.endswith(('.', '"""', '--')):
        return "Removal burden"
    return "removal burden"

for fname in FILES:
    with open(fname) as fh:
        lines = fh.readlines()
    out = []
    n = 0
    for line in lines:
        def _r(m, line=line):
            nonlocal_n = 1
            return repl(m, line)
        new_line, k = re.subn(r"\bQ3\b", lambda m, line=line: repl(m, line), line)
        n += k
        out.append(new_line)
    with open(fname, "w") as fh:
        fh.writelines(out)
    print(f"{fname}: {n} bare-Q3 replacements")
