---
file_format: mystnb
kernelspec:
  name: python3
---

(climate_conditional_mi_demo)=
# Climate Conditional MI

In this notebook, we want to demonstrate how to use conditional mutual
information (CMI) with `infomeasure` and compare several estimator approaches
on a small seasonal climate dataset. It contains 47 October-December (OND)
seasons (1979-2025) of East African rainfall, Niño3.4 and the Indian Ocean
Dipole Mode Index (DMI).

For linear Gaussian variables, CMI has an analytical reference value related to
the partial correlation, $I(X, Y \mid Z)=-\tfrac12\log(1-r_{XY\mid Z}^2)$.
The raw CMI estimates from different approaches have different finite-sample
bias and scale, so we compare them with that reference rather than treating
them as interchangeable.

The bundled {download}`climate_ond_demo.csv` extract is derived from NOAA PSL
Niño3.4 and DMI indices (`nina34.data`, `dmi.data`) and GPCP Version 2.3 monthly
precipitation averaged over 5°S-5°N, 35-50°E. Data provided by the
NOAA/OAR/PSL, Boulder, Colorado, USA, from
[https://psl.noaa.gov/](https://psl.noaa.gov/). GPCP data credit: copyright GPCP,
Adler et al. (2003), *Journal of Hydrometeorology* 4, 1147-1167. The small
derived extract is included only to reproduce this demo.
Reuse of the underlying NOAA PSL and GPCP data remains subject to their
respective terms of use and attribution requirements.

```{code-cell}
import numpy as np
import matplotlib.pyplot as plt
import infomeasure as im
```

```{code-cell}
:tags: [remove-cell]
im.Config.set_log_level("ERROR")
```

## Data

```{code-cell}
data = np.genfromtxt("climate_ond_demo.csv", delimiter=",", names=True)
years = data["year"].astype(int)
nino = data["nino34"]
dmi = data["dmi"]
rain = data["ea_rain"]
print(f"{len(years)} OND seasons: {years.min()}-{years.max()}")
print(f"mean rainfall: {rain.mean():.2f} mm/day")
```

Standardize the three series so that all estimators see comparable scales.

```{code-cell}
def zscore(x):
    return (x - x.mean()) / x.std(ddof=1)

X = zscore(nino)   # conditioning variable: ENSO
D = zscore(dmi)    # candidate driver: IOD
Y = zscore(rain)   # target: East African OND rainfall
```

## Linear baseline and Gaussian reference

Compute the partial correlations and their Gaussian CMI equivalents. This gives
a useful reference, though real climate variables need not be Gaussian.

```{code-cell}
def partial_corr(a, b, c):
    rab = np.corrcoef(a, b)[0, 1]
    rac = np.corrcoef(a, c)[0, 1]
    rbc = np.corrcoef(b, c)[0, 1]
    return (rab - rac * rbc) / np.sqrt((1 - rac ** 2) * (1 - rbc ** 2))

r_dmi = partial_corr(D, Y, X)
r_nino = partial_corr(X, Y, D)
gaussian_cmi_dmi = -0.5 * np.log(1 - r_dmi ** 2)
gaussian_cmi_nino = -0.5 * np.log(1 - r_nino ** 2)

print(
    f"partial r(DMI, rain | Niño3.4) = {r_dmi:.3f} "
    f"-> Gaussian CMI = {gaussian_cmi_dmi:.3f} nats"
)
print(
    f"partial r(Niño3.4, rain | DMI) = {r_nino:.3f} "
    f"-> Gaussian CMI = {gaussian_cmi_nino:.3f} nats"
)
```

## Estimator comparison

For binned approaches, discretize each variable into three equal-frequency bins.
For continuous approaches, pass the standardized values directly. We compare two
conditional associations with the same estimator settings: DMI with rainfall
given ENSO (Niño3.4), and ENSO with rainfall given DMI. This keeps the
comparison internally consistent, even though raw values are not comparable
across estimator families. A fixed seed is passed to the KSG estimator to keep
its tiny tie-breaking noise deterministic.

```{code-cell}
def quantile_bins(values, k=3):
    edges = np.quantile(values, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, values, side="right").astype(int)

Xb, Db, Yb = quantile_bins(X), quantile_bins(D), quantile_bins(Y)

specs = [
    ("KSG (k=5)", "ksg", {"k": 5, "seed": 42}, False),
    (
        "Kernel Gaussian (bw=0.5)",
        "kernel",
        {"kernel": "gaussian", "bandwidth": 0.5},
        False,
    ),
    ("Discrete (3 bins)", "discrete", {}, True),
    ("Ordinal (dim=2)", "ordinal", {"embedding_dim": 2}, False),
]

rows = []
for label, approach, kwargs, binned in specs:
    xa, da, ya = (Xb, Db, Yb) if binned else (X, D, Y)
    cmi_dmi = im.conditional_mutual_information(
        da, ya, cond=xa, approach=approach, **kwargs
    )
    cmi_nino = im.conditional_mutual_information(
        xa, ya, cond=da, approach=approach, **kwargs
    )
    rows.append((label, float(cmi_dmi), float(cmi_nino)))

print(f"{'estimator':26s} {'I(DMI, rain | ENSO)':>22s} {'I(ENSO, rain | DMI)':>22s}")
for label, a, b in rows:
    print(f"{label:26s} {a:22.3f} {b:22.3f}")
```

## Visual comparison

A quick visual summary highlights the contrast between the two conditional
associations and shows how much the absolute CMI values vary across estimators.

```{code-cell}
:tags: [hide-input]
labels = [r[0] for r in rows]
dmi_values = [r[1] for r in rows]
nino_values = [r[2] for r in rows]
y = np.arange(len(labels))
height = 0.36

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
ax = axes[0]
ax.scatter(D, Y, s=28, alpha=0.8, color="#D55E00", edgecolor="white", linewidth=0.4)
ax.set_xlabel("Standardized OND DMI")
ax.set_ylabel("Standardized OND rainfall")
ax.set_title(f"partial r = {r_dmi:.2f} (Gaussian CMI = {gaussian_cmi_dmi:.2f} nats)")
ax.grid(alpha=0.25)

ax = axes[1]
ax.barh(
    y - height / 2,
    dmi_values,
    height,
    color="#D55E00",
    label="I(DMI, rain | ENSO)",
)
ax.barh(
    y + height / 2,
    nino_values,
    height,
    color="#0072B2",
    label="I(ENSO, rain | DMI)",
)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("Conditional MI estimate (nats)")
ax.set_title("Estimator comparison")
ax.legend(loc="lower right", fontsize=8)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
plt.show()
```

The linear baseline suggests a stronger DMI-rainfall association after
conditioning on ENSO than the reverse, and the estimators generally reproduce
that contrast, though the raw estimates differ substantially between estimator
families and finite-sample estimates can even be negative for the weaker
association. For inference on real climate data, calibrate each estimator
against a suitable null (for example, a conditional residual-permutation
surrogate) and check sensitivity to rainfall scale and bandwidth.
