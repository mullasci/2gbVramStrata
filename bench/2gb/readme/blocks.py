"""blocks.py PAGE HEADING - the fenced blocks of a Markdown page under a heading (to the next one of its level), one file each in the
current folder: 1.bash, 2.bash, 3.json, ...  readme.sh runs what the page says, not a copy of it."""
import re, sys
page, heading = open(sys.argv[1], encoding="utf-8").read(), sys.argv[2]
at = page.index("\n" + heading + "\n"); level = heading.split(" ")[0]
end = re.search(r"\n#{1,%d} " % len(level), re.sub(r"```.*?```", lambda m: "`" * len(m[0]), page[at + len(heading) + 2:], flags=re.S))
part = page[at:at + len(heading) + 2 + end.start()] if end else page[at:]
for i, (kind, text) in enumerate(re.findall(r"```(\w+)\n(.*?)```", part, re.S), 1):
    open(f"{i}.{kind}", "w", encoding="utf-8").write(text); print(f"{i}.{kind}: {text.splitlines()[0][:80]}")
