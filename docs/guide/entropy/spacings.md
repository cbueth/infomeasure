---
file_format: mystnb
kernelspec:
  name: python3
---

(spacings_entropy)=
# Spacings Entropy Estimation

Spacings estimators estimate the differential {ref}`entropy <entropy_overview>` of a
one-dimensional continuous random variable directly from the gaps between sorted
samples, without first estimating a probability density. Given the order statistics
$X_{(1)} \le \dots \le X_{(N)}$, a spacing of order $m$ is
$D_{i,m} = X_{(i+m)} - X_{(i)}$. Since only the sorted sample is needed, the estimators
run in $O(N \log N)$ time.

The method is rooted in Vasicek's sample entropy estimator
{cite:p}`vasicekTestNormalityBased1976` and the reviews and extensions by
{cite:t}`beirlantNonparametricEntropyEstimation1997`,
{cite:t}`vanEsEstimatingFunctionalsRelated1992`,
{cite:t}`ebrahimiTwoMeasuresSample1994`, and
{cite:t}`learned-millerICAUsingSpacings2003`.
The Python implementation was adapted by Carlson Büth (2026) from reference
MATLAB implementations by Erik G. Learned-Miller, with the overlapping
m-spacing/RADICAL variant following Learned-Miller and Fisher (2003).

```{admonition} Entropy only
Spacings estimators are only available for **one-dimensional entropy**
(`measure="entropy"` or `"h"`). They are intended for continuous data, but any
one-dimensional sample is accepted: if the data has a discrete component or ties,
zero spacings yield `-inf`. They are not implemented for mutual information,
conditional mutual information, transfer entropy, conditional transfer entropy,
joint/multivariate entropy, or cross-entropy.
```

## Variants

The estimator is available as `approach="spacings"` with a `method` parameter:

- `method="spacing1"`: fixed $m=1$, bias-corrected form

  $$
  \hat{H}_{1} = \frac{1}{N} \sum_{i=1}^{N-1}
  \log\left(N (X_{(i+1)} - X_{(i)})\right) + \gamma,
  $$

  where $\gamma$ is the Euler-Mascheroni constant.

- `method="m_spacing"` (default): overlapping $m_N$-spacing estimator used by RADICAL

  $$
  \hat{H}_{m} = \frac{1}{N-m} \sum_{i=1}^{N-m}
  \log\left(\frac{N+1}{m}(X_{(i+m)} - X_{(i)})\right).
  $$

- `method="van_es"`: bias-corrected van Es estimator

  $$
  \hat{H}_{\mathrm{vE}} = \frac{1}{N-m} \sum_{i=1}^{N-m}
  \log(X_{(i+m)} - X_{(i)}) + \sum_{k=m}^{N} \frac{1}{k}.
  $$

- `method="ebrahimi"`: two-sided clamped-window estimator with boundary weights $c_i$

  $$
  \hat{H}_{\mathrm{E}} = \frac{1}{N} \sum_{i=1}^{N}
  \log\left(\frac{N}{c_i m}(X_{(i+m)} - X_{(i-m)})\right).
  $$

For the last three variants, `m` is optional and defaults to
$\lfloor \sqrt{N} + 0.5 \rfloor$. The `m_spacing` and `van_es` variants require `m < N`,
while `ebrahimi` requires `2 * m < N`.

## Usage

```{code-cell}
import infomeasure as im
import numpy as np

rng = np.random.default_rng(42)
data = rng.normal(loc=0, scale=1, size=500)

im.entropy(data, approach="spacings"), im.entropy(data, approach="spacings", method="ebrahimi", m=10)
```

The variants can be compared directly. For `spacing1`, `m` is fixed to 1 and should be
omitted.

```{code-cell}
for method in ["spacing1", "m_spacing", "van_es", "ebrahimi"]:
    kwargs = {} if method == "spacing1" else {"m": 10}
    result = im.entropy(data, approach="spacings", method=method, **kwargs)
    print(f"{method}: {result:.4f} nats")
```

## Notes and limitations

- Only one-dimensional entropy is supported. Joint/multivariate entropy and
  cross-entropy are not defined for spacings estimators and raise a
  {py:exc}`~infomeasure.utils.exceptions.TheoreticalInconsistencyError`.
- If the data has a discrete component or repeated values, at least one spacing is zero
  and the estimate is `-inf` with a warning. This matches the differential entropy of a
  distribution with non-zero point mass. For rounded or discretized continuous
  measurements, adding small noise on the rounding scale before estimation can avoid
  spurious `-inf` values and approximate the underlying continuous entropy, but should
  only be done deliberately.
- Local values are not available for this estimator and raise `UnsupportedOperation`.
- The data must contain only finite values.

The estimator is implemented in the
{py:class}`SpacingsEntropyEstimator <infomeasure.estimators.entropy.spacings.SpacingsEntropyEstimator>`
class, which is part of the {py:mod}`im.measures.entropy <infomeasure.estimators.entropy>`
module.

```{eval-rst}
.. autoclass:: infomeasure.estimators.entropy.spacings.SpacingsEntropyEstimator
    :noindex:
    :undoc-members:
    :show-inheritance:
```
