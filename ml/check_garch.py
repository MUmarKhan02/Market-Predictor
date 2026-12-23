"""Why is raw GARCH so far off? Prints fitted parameters and bias per ticker."""
import numpy as np
from arch import arch_model

from volatility import STOCKS, dataset, garch

data = dataset(STOCKS, False, 5)
preds = garch(data, data.index.max(), 5)
for s, d in data.groupby("symbol"):
    r = d["ret_1"].sort_index() * 100
    fit = arch_model(r, vol="GARCH", p=1, q=1).fit(disp="off")
    p = fit.params
    gap = preds[s].reindex(d.index) - d["y"]
    print(f"{s:5} alpha={p['alpha[1]']:.3f} beta={p['beta[1]']:.3f} omega={p['omega']:.3f} "
          f"converged={fit.convergence_flag == 0} forecast/actual={np.exp(gap.median()):.2f}x "
          f"daily_std={r.std():.2f}%")

# the comparison refits GARCH in each test period, on less data: check those fits too
from volatility import splits

print("\nPer test period (first one trains on the least data)")
for i, (tr, te) in enumerate(splits(data, 5, False), 1):
    g = garch(data, tr.max(), 5)
    test = data[data.index.isin(te)]
    ratio = {s: np.exp((g[s].reindex(d.index) - d["y"]).median()) for s, d in test.groupby("symbol")}
    worst = max(ratio, key=ratio.get)
    print(f"period {i}: trained on {len(tr)} days, typical forecast/actual "
          f"{np.median(list(ratio.values())):.2f}x, worst {worst} {ratio[worst]:.2f}x")