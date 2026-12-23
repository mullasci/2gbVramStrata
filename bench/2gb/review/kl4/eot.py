"""eot.py TSV... - how much of a pair's KL sits where one side's likeliest token is the end of the text (248044)"""
import sys
EOT = "248044"
for f in sys.argv[1:]:
    R = [l.rstrip("\n").split("\t") for l in open(f)]
    e = [r for r in R if EOT in (r[3], r[5])]
    big = [r for r in R if float(r[2]) > 1]
    k = lambda x: sum(float(r[2]) for r in x)
    rest = [r for r in R if EOT not in (r[3], r[5])]
    print(f"{f}: end of text likeliest for a side at {len(e)} of {len(R)} positions, {100 * k(e) / k(R):.0f}% of the KL; over 1 nat {len(big)}, "
          f"{sum(EOT in (r[3], r[5]) for r in big)} of them there; elsewhere KL {k(rest) / len(rest):.4f}, the same likeliest token {100 * sum(r[3] == r[5] for r in rest) / len(rest):.1f}%")
