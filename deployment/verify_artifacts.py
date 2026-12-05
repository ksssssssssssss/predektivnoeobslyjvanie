"""Сверка CSV, тестовых прогнозов и метрик без сторонних библиотек."""
from pathlib import Path
import ast, csv, json, math, struct, zipfile
from collections import Counter
from itertools import groupby

root = Path(__file__).resolve().parents[1]
raw = list(csv.DictReader((root / "data/raw/predictive_maintenance.csv").open(encoding="utf-8-sig", newline="")))
rejected = [r for r in raw if (r["Target"] == "1") != (r["Failure Type"] != "No Failure")]
rejected_ids = {row["UDI"] for row in rejected}
clean = [row for row in raw if row["UDI"] not in rejected_ids]
counts = Counter(r["Type"] for r in clean)
rates = {k: sum(r["Type"] == k and r["Target"] == "1" for r in clean) / n for k, n in counts.items()}
assert len(raw) == 10000 and len(clean) == 9973
assert len({r["UDI"] for r in raw}) == len(raw) and all(all(r.values()) for r in raw)

def npy(source):
    assert source[:6] == b"\x93NUMPY" and source[6] == 1
    size, = struct.unpack_from("<H", source, 8)
    header = ast.literal_eval(source[10:10+size].decode().strip())
    fmt = {"<i8": "q", "<f8": "d", "<i2": "h", "<i4": "i", "|i1": "b"}[header["descr"]]
    return [v for v, in struct.iter_unpack("<" + fmt, source[10+size:])]

res = json.loads((root / "data/processed/results.json").read_text())
with zipfile.ZipFile(root / "data/processed/test_preds.npz") as z:
    y = npy(z.read("y.npy"))
    assert len(y) == 1995 and sum(y) == 66
    for name, file, expected in [
        ("baseline", "pb.npy", res["baseline_tuned_thr"]),
        *((k, f"p_{k}.npy", v) for k,v in res["models"].items()),
    ]:
        scores = npy(z.read(file))
        tp = sum(p >= expected["threshold"] and t == 1 for p,t in zip(scores,y))
        fp = sum(p >= expected["threshold"] and t == 0 for p,t in zip(scores,y))
        ap = 0
        positives = total = 0
        for score, bin_rows in groupby(sorted(zip(scores, y), reverse=True), key=lambda x:x[0]):
            labels = [label for _,label in bin_rows]
            added = sum(labels)
            positives += added
            total += len(labels)
            ap += added / sum(y) * positives / total
        assert (tp, fp) == (expected["tp"], expected["fp"]), name
        assert math.isclose(ap, expected["pr_auc"], abs_tol=1e-12), name

def wilson(x, n):
    z = 1.959963984540054
    p = x/n
    v = 1 + z*z/n
    middle = (p+z*z/(2*n))/v
    delta = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/v
    return [middle-delta, middle+delta]

out = dict(raw_positive=sum(r["Target"]=="1" for r in raw),
           rejected=Counter((r["Target"]+" / "+r["Failure Type"]) for r in rejected),
           clean_counts=counts, rates=rates, recall_ci=wilson(59,66), fpr_ci=wilson(11,1929),
           checked="CSV rows and held-out predictions of baseline and five trained models")
print(json.dumps(out,ensure_ascii=False,indent=2))

