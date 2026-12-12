---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.14.5
kernelspec:
  display_name: adaptive
  language: python
  name: python3
---

# Benchmarks

At the same number of function evaluations, how closely do adaptive and uniform samples reconstruct a function by linear interpolation?

Every method in a comparison gets exactly $N$ training evaluations, including the domain endpoints or corners. A vectorized call at $k$ points counts as $k$ evaluations.

We score each scalar interpolant against the analytic function on the **same separate uniform grid of cell midpoints**. The score is root mean squared error (RMSE), $\sqrt{\operatorname{mean}[(\hat{f} - f)^2]}$, in units of the function output. The reference evaluations do not inform sampling and do not count toward $N$. This finite grid estimates error over the domain; it is not an error bound and can miss features finer than its spacing. We compare evaluation counts, not wall time or learner overhead.

```{code-cell} ipython3
:tags: [hide-input]

from functools import partial
from io import BytesIO

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from matplotlib.figure import Figure
from scipy.interpolate import LinearNDInterpolator

import adaptive
from adaptive.learner.learner1D import curvature_loss_function


def midpoints(bounds, n):
    lo, hi = bounds
    return lo + (np.arange(n) + 0.5) * ((hi - lo) / n)


def rmse(prediction, truth):
    assert prediction.shape == truth.shape and truth.ndim == 1
    error = np.sqrt(np.mean((prediction - truth) ** 2))
    assert np.isfinite(error)
    return error


def show_scores(rows, columns):
    with pd.option_context("display.float_format", "{:.4g}".format):
        display(pd.DataFrame(rows, columns=columns).set_index("Function"))


def show_figure(fig):
    # Publish image data without relying on the kernel's Matplotlib backend.
    with BytesIO() as png:
        fig.savefig(png, format="png", dpi=150)
        display(Image(data=png.getvalue()))
```

## Benchmarks 1D

Uniform sampling knows the budget in advance and lays out an endpoint-inclusive `linspace` for each $N$. In contrast, [`Learner1D`][adaptive.Learner1D] chooses points sequentially and can be stopped or resumed without discarding earlier samples. Its default loss balances the lengths of segments in scaled $(x, f(x))$ coordinates, not their interpolation errors. We also try [`curvature_loss_function()`][adaptive.learner.learner1D.curvature_loss_function], which uses neighboring samples to give more weight to bends in the curve.

### A narrow peak at 128 locations

The function is a straight line plus a unit-height peak with half-width $a = 0.01$. A training sample within $\pm a$ of the center counts as a **hit**: the peak contributes at least half its height above the line there. A hit measures discovery, not reconstruction accuracy.

Each method samples the same 128 functions, one per seeded center, without being told the center. At each checkpoint we advance the same two learners with `adaptive.runner.simple`, but rebuild the uniform grid for that budget. All RMSE scores in 1D use 16,384 reference midpoints per domain.

```{code-cell} ipython3
a = 0.01
peak_bounds = (-1, 1)
offsets = np.random.default_rng(42).uniform(-0.5, 0.5, 128)
budgets = [8, 12, 16, 24, 34, 48, 64, 96, 128, 160, 192, 224, 256]


def peak(x, offset=0.123):
    return x + a**2 / (a**2 + (x - offset) ** 2)
```

```{code-cell} ipython3
:tags: [hide-input]

methods = ("Uniform", "Default loss", "Curvature loss")
colors = ("#555555", "#0072B2", "#D55E00")
styles = ("--", "-", "-.")
ref_1d = 16_384


def samples_1d(f, bounds, budgets):
    learners = [
        adaptive.Learner1D(f, bounds),
        adaptive.Learner1D(f, bounds, loss_per_interval=curvature_loss_function()),
    ]
    for n in budgets:
        x = np.linspace(*bounds, n)
        samples = [(x, f(x))]
        for learner in learners:
            adaptive.runner.simple(learner, npoints_goal=n)
            samples.append(learner.to_numpy().T)
        assert all(len(xs) == len(ys) == n for xs, ys in samples)
        yield samples


def peak_hit(x, offset):
    return np.any(np.abs(x - offset) <= a)


errors = np.empty((len(methods), len(budgets), len(offsets)))
hits = np.empty(errors.shape, dtype=bool)
x_ref = midpoints(peak_bounds, ref_1d)
for trial, offset in enumerate(offsets):
    f = partial(peak, offset=offset)
    truth = f(x_ref)
    for j, samples in enumerate(samples_1d(f, peak_bounds, budgets)):
        for i, (x, y) in enumerate(samples):
            errors[i, j, trial] = rmse(np.interp(x_ref, x, y), truth)
            hits[i, j, trial] = peak_hit(x, offset)
```

The upper panel shows the median RMSE and the 10th–90th percentiles across centers (not confidence intervals). The lower panel counts the fraction of centers hit at each budget. For the non-nested uniform grids, a hit at one budget need not carry over to the next.

```{code-cell} ipython3
:tags: [hide-input]

target = 0.01
fig = Figure(figsize=(7.2, 5.2))
ax_error, ax_hit = fig.subplots(2, 1, sharex=True)
for i, (method, color, style) in enumerate(zip(methods, colors, styles)):
    low, median, high = np.quantile(errors[i], [0.1, 0.5, 0.9], axis=-1)
    ax_error.fill_between(budgets, low, high, color=color, alpha=0.13)
    ax_error.plot(budgets, median, style, color=color, marker=".", label=method)
    ax_hit.plot(budgets, 100 * hits[i].mean(axis=-1), style, color=color, marker=".")
ax_error.axhline(target, color="0.45", linestyle=":", linewidth=1)
ax_error.set(yscale="log", ylabel="RMSE (function units)")
ax_hit.set_xscale("log", base=2)
ticks = [8, 16, 34, 64, 128, 256]
ax_hit.set_xticks(ticks, labels=ticks)
ax_hit.set(xlabel="Training evaluations (N)", ylabel="Centers hit (%)", ylim=(-3, 103))
for ax in (ax_error, ax_hit):
    ax.grid(axis="y", alpha=0.25)
fig.legend(loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.93))
show_figure(fig)
```

How many evaluations suffice on this family? The table gives the **first tested** $N$ at which at least 90% of the centers had RMSE at or below 0.01 (the dotted line). This is an empirical result for these centers and this particular peak width, not a minimum over all budgets or a guarantee for new functions.

```{code-cell} ipython3
:tags: [hide-input]

rows = []
for method, rates in zip(methods, (errors <= target).mean(axis=-1)):
    first = next((n for n, rate in zip(budgets, rates) if rate >= 0.9), "Not reached")
    rows.append((method, first))
pd.DataFrame(rows, columns=["Method", "First tested N"]).set_index("Method")
```

### What if the learner does not see the peak?

As a separate check, stop the default learner by its internal loss rather than by an evaluation budget. A small loss says something about the **observed** segments, not what lies between them. If any runs miss, the close-up shows the first miss in seeded order, with dots marking the two training samples that bracket the peak.

```{code-cell} ipython3
:tags: [hide-input]

misses = 0
first_miss = None
for offset in offsets:
    learner = adaptive.Learner1D(partial(peak, offset=offset), peak_bounds)
    adaptive.runner.simple(learner, loss_goal=0.1)
    x, y = learner.to_numpy().T
    if not peak_hit(x, offset):
        misses += 1
        if first_miss is None:
            first_miss = (offset, x, y)
display(
    Markdown(
        f"> **Warning:** At `loss_goal=0.1`, the default learner stopped without a "
        f"peak hit for **{misses} of {len(offsets)} centers**. "
        "Reaching the target did not guarantee discovery."
    )
)
if first_miss is not None:
    offset, x, y = first_miss
    i = np.searchsorted(x, offset)
    x, y = x[i - 1 : i + 1], y[i - 1 : i + 1]
    close_up = x_ref[(x[0] <= x_ref) & (x_ref <= x[1])]
    fig = Figure(figsize=(7.2, 2.6))
    ax = fig.subplots()
    ax.plot(close_up, peak(close_up, offset), color="black", lw=1, label="Analytic truth")
    ax.plot(x, y, styles[1], color=colors[1], marker=".", label="Learner interpolant")
    ax.set(xlabel="x", ylabel="f(x)")
    ax.legend(frameon=False)
    fig.tight_layout()
    show_figure(fig)
```

The peak above has tails that can influence sampling even before a hit. To see what changes without those hints, use a smooth compact bump on the same straight line with the same centers, height and half-width. Its support radius is $a\sqrt{1 + 1/\log 2}$ so that it falls to half height at distance $a$. Outside that support the samples look exactly like the background line. Here are the hit counts (out of 128 centers) at $N=34$ for both shapes.

```{code-cell} ipython3
:tags: [hide-input]

def bump(x, amplitude=1, center=0, radius=0.5):
    z = (np.asarray(x) - center) / radius
    inside = np.abs(z) < 1
    value = np.zeros_like(z)
    value[inside] = amplitude * np.exp(-1 / (1 - z[inside] ** 2))
    return value.item() if value.ndim == 0 else value


def compact_peak(x, offset):
    radius = a * np.sqrt(1 + 1 / np.log(2))
    return x + bump(x, amplitude=np.e, center=offset, radius=radius)


control_n = 34
control_hits = np.zeros(len(methods), dtype=int)
for offset in offsets:
    f = partial(compact_peak, offset=offset)
    (samples,) = samples_1d(f, peak_bounds, [control_n])
    control_hits += [peak_hit(x, offset) for x, _ in samples]
tailed_hits = hits[:, budgets.index(control_n)].sum(axis=-1)
pd.DataFrame(
    {"Peak with tails": tailed_hits, "Compact peak": control_hits},
    index=pd.Index(methods, name="Method"),
)
```

Uniform sampling hits the same centers because its sample locations do not depend on the values. The learners, particularly curvature loss, hit fewer compact peaks than tailed peaks at this budget.

### Nine fixed examples

These single functions show different interpolation problems at $N=34$ ($N=20$ for the step). Compare raw RMSE **within** a row: domains and output scales differ. In particular, the single peak at $x=0.123$ is close to the midpoint-refinement location $x=0.125$. That alignment is not representative of all 128 centers. Centered features, especially those at zero, can also favor sampling patterns that happen to include the center.

```{code-cell} ipython3
:tags: [hide-input]

def gaussian(x):
    sigma = 0.5
    return np.exp(-(x**2) / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)


def exponential_decay(x):
    return np.exp(-x)


def lorentzian(x):
    half_width = 0.15
    return (1 / np.pi) * half_width / (x**2 + half_width**2)


def sinc(x):
    return np.sinc(x / np.pi)


def step(x):
    return np.heaviside(x, 0.5)


def damped_oscillation(x):
    return np.exp(-0.1 * x) * np.sin(x)


def exact_step_rmse(x, y):
    # Split at the jump, then integrate the square of each linear residual exactly.
    edges = np.union1d(x, [0])
    values = np.interp(edges, x, y)
    truth = edges[1:] > 0
    left, right = values[:-1] - truth, values[1:] - truth
    squared = (left**2 + left * right + right**2) / 3
    return np.sqrt(np.average(squared, weights=np.diff(edges)))


examples_1d = [
    ("Sharp peak", peak, peak_bounds),
    ("Gaussian", gaussian, (-5, 5)),
    ("Sinusoidal", np.sin, (-2 * np.pi, 2 * np.pi)),
    ("Exponential decay", exponential_decay, (0, 5)),
    ("Lorentzian", lorentzian, (-5, 5)),
    ("Sinc", sinc, (-10, 10)),
    ("Step (Heaviside)", step, (-5, 5)),
    ("Damped oscillation", damped_oscillation, (-10, 10)),
    ("Bump (compact support)", bump, (-5, 5)),
]
rows, curves = [], {}
for name, f, bounds in examples_1d:
    n = 20 if f is step else 34
    (samples,) = samples_1d(f, bounds, [n])
    x_ref = midpoints(bounds, ref_1d)
    truth = f(x_ref)
    scores = [rmse(np.interp(x_ref, x, y), truth) for x, y in samples]
    if f is step:
        exact = [exact_step_rmse(x, y) for x, y in samples]
        assert min(exact) > 0 and np.allclose(scores, exact, rtol=0.002, atol=0)
    rows.append((name, f"[{bounds[0]:.4g}, {bounds[1]:.4g}]", n, *scores))
    curves[name] = (x_ref, truth, samples)
```

The dots mark training samples. The sharp peak, Gaussian, Lorentzian, step, and compact bump panels zoom in on their features; scores still use the full domains. The sharp peak zoom shows what the uniform grid missed in that particular alignment. For the sinusoidal function, uniform sampling gives lower RMSE than either learner at this budget. The step has a jump that linear interpolation can only smear over a finite interval. We check its nonzero scores against RMSE computed by integrating the squared residual exactly on each piece.

```{code-cell} ipython3
:tags: [hide-input]

zooms = {
    "Gaussian": (-2, 2),
    "Lorentzian": (-1, 1),
    "Step (Heaviside)": (-1, 1),
    "Bump (compact support)": (-1, 1),
}
fig = Figure(figsize=(7.2, 5.8))
axes = fig.subplots(3, 3)
for ax, (name, (x_ref, truth, samples)) in zip(axes.flat, curves.items()):
    ax.plot(x_ref, truth, color="black", linewidth=1, label="Analytic truth")
    for (x, y), method, color, style in zip(samples, methods, colors, styles):
        ax.plot(x, y, style, color=color, linewidth=1, marker=".", label=method)
    ax.set_title(name, fontsize=10)
    ax.locator_params(nbins=4)
    ax.tick_params(labelsize=8)
    if name == "Sharp peak":
        ax.set(xlim=(0.02, 0.22), ylim=(0, None))
    elif name in zooms:
        ax.set_xlim(zooms[name])
fig.supxlabel("x", fontsize=10)
fig.supylabel("f(x)", fontsize=10)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0, 1, 0.93))
show_figure(fig)
show_scores(rows, ["Function", "Bounds (approx.)", "N", *methods])
```

## Benchmarks 2D

Here a $32 \times 32$ uniform grid and the default [`Learner2D`][adaptive.Learner2D] both get $N = 1024$ evaluations. To compare sample locations, we triangulate both sets with the same piecewise-linear interpolator, SciPy's `LinearNDInterpolator`, in the original $(x, y)$ coordinates rather than using `Learner2D`'s own rescaled triangulation. We score both on the same $1000 \times 1000$ midpoint grid per domain. On the steep ramp, the reference grid places 50 columns across the ramp strip; jumps at the strip edges still make the score sensitive to resolution.

```{code-cell} ipython3
:tags: [hide-input]

def ring(xy):
    x, y = xy
    return x + np.exp(-((x**2 + y**2 - 0.75**2) ** 2) / 0.2**4)


def gaussian_surface(xy):
    x, y = xy
    return np.exp(-(x**2 + y**2) / 2) / (2 * np.pi)


def sinusoidal_surface(xy):
    x, y = xy
    return np.sin(0.3 * x) * np.sin(3 * y)


def circular_peak(xy):
    x, y = xy
    r = np.sqrt(x**2 + y**2)
    return r + 0.01**2 / (0.01**2 + r**2)


def paraboloid(xy):
    x, y = xy
    return x**2 + y**2


def cross(xy):
    x, y = xy
    return np.exp(-(x**2 + y**2) / 0.2**2) * (
        np.cos(4 * np.pi * x) + np.cos(4 * np.pi * y)
    )


def mexican_hat(xy):
    x, y = xy
    r2 = x**2 + y**2
    return (1 - r2) * np.exp(-r2 / 2)


def saddle(xy):
    x, y = xy
    return x**2 - y**2


def steep_ramp(xy):
    x, y = xy
    return np.where(np.abs(x) < 0.05, 10 * x + y, y)


def localized_sharp_peak(xy):
    x, y = xy
    r = np.sqrt(x**2 + y**2)
    return r + 0.01**4 / (0.01**4 + r**4)


def ridge_function(xy):
    x, y = xy
    return np.exp(-100 * y**2) * np.sin(x)


unit_box = ((-1, 1),) * 2
examples_2d = [
    ("Sharp ring", ring, unit_box),
    ("Gaussian surface", gaussian_surface, ((-5, 5),) * 2),
    ("Sinusoidal surface", sinusoidal_surface, ((-2 * np.pi, 2 * np.pi),) * 2),
    ("Circular peak", circular_peak, unit_box),
    ("Paraboloid", paraboloid, ((-5, 5),) * 2),
    ("Cross-shaped function", cross, unit_box),
    ("Mexican hat", mexican_hat, ((-2, 2),) * 2),
    ("Saddle surface", saddle, ((-2, 2),) * 2),
    ("Steep linear ramp", steep_ramp, unit_box),
    ("Localized sharp peak", localized_sharp_peak, unit_box),
    ("Ridge", ridge_function, ((-2, 2), (-1, 1))),
]
```

```{code-cell} ipython3
:tags: [hide-input]

def xy_grid(x, y):
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


side, ref_2d = 32, 1000
n = side**2
rows = []
for name, f, bounds in examples_2d:
    uniform = xy_grid(*(np.linspace(*b, side) for b in bounds))
    learner = adaptive.Learner2D(f, bounds)
    adaptive.runner.simple(learner, npoints_goal=n)
    data = learner.to_numpy()
    assert uniform.shape == (n, 2) and data.shape == (n, 3)

    ref_xy = xy_grid(*(midpoints(b, ref_2d) for b in bounds))
    truth = f(ref_xy.T)
    predict_uniform = LinearNDInterpolator(uniform, f(uniform.T))(ref_xy)
    predict_adaptive = LinearNDInterpolator(data[:, :2], data[:, 2])(ref_xy)
    rows.append((name, n, rmse(predict_uniform, truth), rmse(predict_adaptive, truth)))
    if f is ring:
        ring_fields = [truth, predict_uniform, predict_adaptive]
        ring_points = [None, uniform, data[:, :2]]
show_scores(rows, ["Function", "N", "Uniform", "Adaptive"])
```

For the ring, compare the reconstructions on the same color scale. The dots show where each method spent its evaluations. The learner resolves the narrow ring better at this budget, but concentrating points is not always helpful: the uniform grid has lower RMSE on the paraboloid and saddle.

```{code-cell} ipython3
:tags: [hide-input]

fig = Figure(figsize=(7.2, 2.6), layout="constrained")
axes = fig.subplots(1, 3, sharex=True, sharey=True)
vmin, vmax = min(v.min() for v in ring_fields), max(v.max() for v in ring_fields)
for ax, title, values, points in zip(
    axes, ("Analytic truth", "Uniform", "Adaptive"), ring_fields, ring_points
):
    image = ax.imshow(
        values.reshape(ref_2d, ref_2d),
        extent=(-1, 1, -1, 1),
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    if points is not None:
        ax.scatter(*points.T, s=1, color="white", alpha=0.38)
    ax.set(title=title, xlabel="x", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
axes[0].set_ylabel("y")
fig.colorbar(image, ax=axes, label="f(x, y)", shrink=0.8)
show_figure(fig)
```
