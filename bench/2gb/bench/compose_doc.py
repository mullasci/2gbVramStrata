"""compose_doc.py TEMPLATE BENCH_DB OUT - the benchmark report: TEMPLATE's prose with report_tables.py's tables in it.

TEMPLATE marks where a table section goes with {{S<n>}} (the body of report_tables.py's "## <n>." section, without
its heading) and {{S<n>.<k>}} for the k-th "###" subsection of section n (without its heading).
"""
import pathlib
import re
import subprocess
import sys

template, db, out = sys.argv[1:4]
here = pathlib.Path(__file__).parent
tables = subprocess.run([sys.executable, "-I", str(here / "report_tables.py"), db], check=True,
                        capture_output=True, text=True, encoding="utf-8").stdout

sections = {}
for part in re.split(r"(?m)^## (?=\d+\.)", tables)[1:]:
    head, _, body = part.partition("\n")
    n = head.split(".", 1)[0]
    subs = re.split(r"(?m)^### .*\n", body)
    sections[n] = body.strip()
    for k, sub in enumerate(subs):
        sections[f"{n}.{k}"] = sub.strip()

text = pathlib.Path(template).read_text(encoding="utf-8")
missing = []


def put(m):
    key = m.group(1)
    if key not in sections:
        missing.append(key)
        return f"*(no runs yet: {key})*"
    return sections[key]


text = re.sub(r"\{\{S([\d.]+)\}\}", put, text)
pathlib.Path(out).write_text(text, encoding="utf-8", newline="\n")
print(f"wrote {out}; sections {sorted(sections)}; missing {missing}")
