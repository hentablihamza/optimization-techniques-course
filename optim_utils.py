"""optim_utils.py -- shared helpers for the *Optimization Techniques* course.

Everything here is small, plain NumPy and written to be read.  The notebooks
import this module as ``ou``.  Every optimizer is implemented *from scratch*;
the notebooks print its source with ``ou.show_source(...)`` and walk through it.

Sections
--------
1. housekeeping (seeds, figure saving, GIF writer, step slider, show_source)
2. test functions (Sphere, Rastrigin, Ackley, Rosenbrock) and the budgeted optimizer harness
3. single-objective optimizers (random search ... Bayesian optimization)
4. travelling salesman + ant colony optimization
5. multi-objective optimization (NSGA-II, hypervolume)
6. plotting and animation helpers
7. chemistry: Lennard-Jones clusters and molecular torsions (RDKit imported lazily)
8. chemistry: genetic algorithm on molecules (RDKit imported lazily)
"""
from __future__ import annotations

import functools
import inspect
import itertools
import math
import os
import random
from collections import deque
from dataclasses import dataclass, field

import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message=".*close to the specified.*")   # scikit-learn's GP optimizer chatter

# ---------------------------------------------------------------------------
# 1. housekeeping
# ---------------------------------------------------------------------------
_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "figures")


def set_docs_dir(path):
    """Where ``save_fig`` / ``save_gif`` write their files."""
    global _DOCS_DIR
    _DOCS_DIR = path
    os.makedirs(_DOCS_DIR, exist_ok=True)


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 120, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "font.size": 10,
        "axes.titlesize": 11, "figure.autolayout": False,
    })


def save_fig(fig, name, dpi=110):
    os.makedirs(_DOCS_DIR, exist_ok=True)
    path = os.path.join(_DOCS_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def _recompress_gif(path, colors=48):
    """Shrink a GIF: adaptive palette with few colours + optimisation."""
    from PIL import Image
    im = Image.open(path)
    frames, durations = [], []
    try:
        while True:
            frames.append(im.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                                                     dither=Image.Dither.NONE))
            durations.append(im.info.get("duration", 150))
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)


def save_gif(anim, name, fps=6, dpi=70, colors=48):
    """Write a FuncAnimation as a small GIF (pillow writer + palette shrink)."""
    from matplotlib.animation import PillowWriter
    os.makedirs(_DOCS_DIR, exist_ok=True)
    path = os.path.join(_DOCS_DIR, name)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(anim._fig)
    _recompress_gif(path, colors)
    return path


def save_pil(img, name):
    """Save a PIL image (for example an RDKit molecule grid) in the figures folder."""
    os.makedirs(_DOCS_DIR, exist_ok=True)
    path = os.path.join(_DOCS_DIR, name)
    img.save(path)
    return path


def gif_size_kb(name):
    return os.path.getsize(os.path.join(_DOCS_DIR, name)) / 1024


def step_slider(draw, n_steps, description="step"):
    """Show an interactive slider that calls ``draw(step)`` (0 .. n_steps-1).

    Works in Jupyter and Colab.  When ``ipywidgets`` is missing (or the page is
    only being *rendered*, e.g. on GitHub, or run headless in CI) the slider is
    skipped and the last step is drawn as a normal static figure, so the cell
    never fails.
    """
    try:
        import ipywidgets as widgets
        from IPython import get_ipython
        from IPython.display import display
        ip = get_ipython()
        if ip is None or not hasattr(ip, "kernel") or os.environ.get("OPTIM_STATIC"):
            raise ImportError("no interactive kernel")
    except Exception:
        draw(n_steps - 1)
        plt.show()
        print("(Interactive slider needs Jupyter or Colab - showing the final step instead.)")
        return None
    slider = widgets.IntSlider(value=0, min=0, max=n_steps - 1, step=1,
                               description=description,
                               layout=widgets.Layout(width="60%"))
    out = widgets.Output()

    def _update(change=None):
        with out:
            out.clear_output(wait=True)
            draw(slider.value)
            plt.show()

    slider.observe(_update, names="value")
    display(widgets.VBox([slider, out]))
    _update()
    # Also leave one static picture in the notebook so it still renders on GitHub.
    draw(n_steps - 1)
    plt.show()
    return None


def show_source(*funcs):
    """Print the source code of one or more optimizers (the 'from scratch' part)."""
    for fn in funcs:
        core = getattr(fn, "core", fn)
        print(inspect.getsource(core))


# ---------------------------------------------------------------------------
# 2. test functions and the budgeted optimizer harness
# ---------------------------------------------------------------------------
def sphere(x):
    x = np.asarray(x, float)
    return np.sum(x ** 2, axis=-1)


def rastrigin(x):
    x = np.asarray(x, float)
    return 10.0 * x.shape[-1] + np.sum(x ** 2 - 10.0 * np.cos(2 * np.pi * x), axis=-1)


def ackley(x):
    x = np.asarray(x, float)
    d = x.shape[-1]
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=-1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * x), axis=-1) / d) + 20.0 + np.e)


def rosenbrock(x):
    x = np.asarray(x, float)
    return np.sum(100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1.0 - x[..., :-1]) ** 2, axis=-1)


@dataclass
class TestFunction:
    name: str
    f: callable
    lo: float
    hi: float
    x_star: float     # coordinate of the global minimum (same in every dimension)
    f_star: float = 0.0
    note: str = ""

    def __call__(self, x):
        return self.f(x)

    def bounds(self, d):
        return np.tile([self.lo, self.hi], (d, 1)).astype(float)


FUNCS = {
    "sphere": TestFunction("Sphere", sphere, -5.12, 5.12, 0.0, note="one smooth bowl"),
    "rastrigin": TestFunction("Rastrigin", rastrigin, -5.12, 5.12, 0.0, note="a grid of many local minima"),
    "ackley": TestFunction("Ackley", ackley, -5.0, 5.0, 0.0, note="flat outside, one deep hole"),
    "rosenbrock": TestFunction("Rosenbrock", rosenbrock, -2.048, 2.048, 1.0, note="a narrow curved valley"),
}


class ShiftedFunction:
    """A test function whose minimum has been moved away from the centre of the search box.

    Several optimizers (those that average or blend points) get an unfair advantage when the
    optimum sits exactly at the centre, which is where Sphere, Rastrigin and Ackley have it.
    ``ShiftedFunction(tf, d, seed)`` evaluates ``tf(x - s)``; its minimum is at ``x_opt = x* + s``.
    """

    def __init__(self, tf, d, seed=1, frac=0.4):
        self.base = tf
        s = np.random.default_rng(seed).uniform(-frac, frac, d) * tf.hi
        self.shift = s
        self.name = tf.name + " (shifted)"
        self.lo, self.hi = tf.lo, tf.hi
        self.x_opt = tf.x_star + s
        self.f_star = tf.f_star
        self.note = tf.note

    def __call__(self, x):
        return self.base.f(np.asarray(x, float) - self.shift)

    f = property(lambda self: self.__call__)

    def bounds(self, d):
        return self.base.bounds(d)


class BudgetExhausted(Exception):
    """Raised when an optimizer asks for more evaluations than the budget allows."""


class Objective:
    """Wraps a function: counts evaluations, enforces the budget, remembers the best."""

    def __init__(self, f, budget, trace=False):
        self.f, self.budget, self.trace = f, int(budget), trace
        self.n = 0
        self.best = np.inf
        self.best_x = None
        self.history = []     # best-so-far after each evaluation
        self.snaps = []       # optional snapshots (for animations)

    def __call__(self, x):
        if self.n >= self.budget:
            raise BudgetExhausted
        x = np.asarray(x, float)
        v = float(self.f(x))
        self.n += 1
        if v < self.best:
            self.best, self.best_x = v, x.copy()
        self.history.append(self.best)
        return v

    def many(self, X):
        return np.array([self(x) for x in X])

    def snap(self, **kw):
        if self.trace:
            self.snaps.append({k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
                               for k, v in kw.items()})


@dataclass
class Result:
    x: np.ndarray
    fun: float
    history: np.ndarray        # best-so-far value after each evaluation (length = budget)
    n_evals: int
    snaps: list = field(default_factory=list)


def optimizer(core):
    """Turn ``core(obj, bounds, rng, **params)`` into ``run(f, bounds, budget, seed, **params)``."""
    @functools.wraps(core)
    def run(f, bounds, budget=1000, seed=0, trace=False, **params):
        bounds = np.asarray(bounds, float)
        rng = np.random.default_rng(seed)
        obj = Objective(f, budget, trace)
        try:
            core(obj, bounds, rng, **params)
        except BudgetExhausted:
            pass
        hist = np.array(obj.history + [obj.best] * (obj.budget - len(obj.history)))
        return Result(obj.best_x, obj.best, hist, obj.n, obj.snaps)
    run.core = core
    return run


def random_point(bounds, rng, n=None):
    lo, hi = bounds[:, 0], bounds[:, 1]
    size = (len(lo),) if n is None else (n, len(lo))
    return lo + rng.random(size) * (hi - lo)


def clip(x, bounds):
    return np.clip(x, bounds[:, 0], bounds[:, 1])


# ---------------------------------------------------------------------------
# 3. single-objective optimizers
# ---------------------------------------------------------------------------
@optimizer
def random_search(obj, bounds, rng):
    """Pure random search: sample uniformly, keep the best (the baseline)."""
    while True:                                  # ends by itself when the budget is used up
        obj(random_point(bounds, rng))


@optimizer
def hill_climbing(obj, bounds, rng, step=0.1, restart_after=None):
    """Stochastic hill climbing.  Propose a nearby point; keep it if it is not worse.

    ``step`` is a fraction of the search range.  With ``restart_after=k`` the search
    jumps to a fresh random point after k tries without improvement (random restarts).
    """
    span = bounds[:, 1] - bounds[:, 0]
    x = random_point(bounds, rng)
    fx = obj(x)
    stuck = 0
    while True:
        obj.snap(current=x, f=fx)
        y = clip(x + rng.normal(0.0, step * span), bounds)
        fy = obj(y)
        if fy <= fx:                             # accept only if not worse
            stuck = 0 if fy < fx else stuck + 1
            x, fx = y, fy
        else:
            stuck += 1
        if restart_after is not None and stuck >= restart_after:
            x = random_point(bounds, rng)
            fx = obj(x)
            stuck = 0


@optimizer
def simulated_annealing(obj, bounds, rng, T0=3.0, T_end=0.05, step=0.05, shrink=False):
    """Simulated annealing with geometric cooling from T0 to T_end over the whole budget.

    ``step`` is the size of a proposal as a fraction of the range.  With ``shrink=True`` the step
    also gets smaller as the temperature falls (an extra trick; the textbook method keeps it fixed).
    """
    span = bounds[:, 1] - bounds[:, 0]
    alpha = (T_end / T0) ** (1.0 / max(obj.budget - 1, 1))      # cooling factor per step
    T = T0
    x = random_point(bounds, rng)
    fx = obj(x)
    while True:
        obj.snap(current=x, f=fx, T=T)
        scale = step * (0.05 + 0.95 * T / T0) if shrink else step
        y = clip(x + rng.normal(0.0, scale * span), bounds)
        fy = obj(y)
        delta = fy - fx
        if delta <= 0 or rng.random() < math.exp(-delta / T):   # sometimes accept a worse point
            x, fx = y, fy
        T *= alpha


@optimizer
def genetic_algorithm(obj, bounds, rng, pop=40, p_cross=0.9, p_mut=0.15, sigma=0.1, k=3, elite=2, alpha=0.3):
    """Real-coded GA: tournament selection, blend (BLX-alpha) crossover, Gaussian mutation, elitism."""
    d = len(bounds)
    span = bounds[:, 1] - bounds[:, 0]
    X = random_point(bounds, rng, pop)
    fit = obj.many(X)
    while True:
        obj.snap(pop=X, fit=fit)
        order = np.argsort(fit)
        new = [X[i].copy() for i in order[:elite]]                        # elitism
        while len(new) < pop:
            # selection: best of k random individuals, twice
            i = min(rng.integers(0, pop, k), key=lambda j: fit[j])
            j = min(rng.integers(0, pop, k), key=lambda j: fit[j])
            a, b = X[i], X[j]
            if rng.random() < p_cross:                                    # crossover
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                ext = alpha * (hi - lo)
                child = rng.uniform(lo - ext, hi + ext)
            else:
                child = a.copy()
            mask = rng.random(d) < p_mut                                  # mutation
            child = child + mask * rng.normal(0.0, sigma * span)
            new.append(clip(child, bounds))
        X = np.array(new[:pop])
        fit = np.concatenate([fit[order[:elite]], obj.many(X[elite:])])


@optimizer
def differential_evolution(obj, bounds, rng, pop=None, F=0.5, CR=0.9, strategy="rand1bin"):
    """Differential evolution.  strategy: 'rand1bin' (DE/rand/1/bin) or 'best1bin' (DE/best/1/bin)."""
    d = len(bounds)
    n = pop or max(20, 8 * d)
    X = random_point(bounds, rng, n)
    fit = obj.many(X)
    while True:
        obj.snap(pop=X, fit=fit)
        best = X[np.argmin(fit)]
        trials = np.empty_like(X)
        mutants = np.empty_like(X)
        for i in range(n):
            others = [j for j in range(n) if j != i]
            r1, r2, r3 = rng.choice(others, 3, replace=False)
            if strategy == "rand1bin":
                v = X[r1] + F * (X[r2] - X[r3])                           # mutation: DE/rand/1
            else:
                v = best + F * (X[r1] - X[r2])                            # mutation: DE/best/1
            v = clip(v, bounds)
            cross = rng.random(d) < CR                                    # binomial crossover
            cross[rng.integers(d)] = True                                 # at least one gene from v
            trials[i] = np.where(cross, v, X[i])
            mutants[i] = v
        obj.snap(pop=X, fit=fit, trials=trials, mutants=mutants)
        f_trial = obj.many(trials)
        better = f_trial <= fit                                           # selection: greedy one-to-one
        X = np.where(better[:, None], trials, X)
        fit = np.where(better, f_trial, fit)


@optimizer
def pso(obj, bounds, rng, n=25, w=0.72, c1=1.49, c2=1.49, vmax=0.2):
    """Particle swarm optimization (global-best topology, constriction-style weights)."""
    d = len(bounds)
    span = bounds[:, 1] - bounds[:, 0]
    X = random_point(bounds, rng, n)
    V = rng.uniform(-0.1, 0.1, (n, d)) * span
    fit = obj.many(X)
    P, pfit = X.copy(), fit.copy()                # personal bests
    while True:
        g = P[np.argmin(pfit)]                    # global best
        obj.snap(pop=X, vel=V, pbest=P, gbest=g, fit=fit)
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        V = np.clip(V, -vmax * span, vmax * span)
        X = clip(X + V, bounds)
        fit = obj.many(X)
        better = fit < pfit
        P[better], pfit[better] = X[better], fit[better]


@optimizer
def tabu_search(obj, bounds, rng, n_neighbors=12, step=0.15, tabu_size=25, tabu_radius=0.03, patience=25):
    """Tabu search for continuous problems.

    Each iteration looks at ``n_neighbors`` nearby candidates and moves to the best one that is
    not *tabu* (close to a recently visited point), even if it is worse than where we are.
    A tabu candidate is allowed only if it beats the best ever seen (aspiration).
    When nothing improves for ``patience`` iterations we shrink the step (intensify), and after
    several shrinks we jump to a new random area (diversify).
    """
    span = bounds[:, 1] - bounds[:, 0]
    x = random_point(bounds, rng)
    fx = obj(x)
    tabu = deque(maxlen=tabu_size)
    cur_step, since_best, best_here = step, 0, fx
    while True:
        obj.snap(current=x, f=fx, tabu=np.array(tabu) if tabu else np.empty((0, len(x))))
        tabu.append(x.copy())
        T = np.array(tabu)
        cands = []
        for _ in range(n_neighbors):
            y = clip(x + rng.normal(0.0, cur_step * span), bounds)
            fy = obj(y)
            is_tabu = np.any(np.linalg.norm((T - y) / span, axis=1) < tabu_radius)
            if (not is_tabu) or fy < obj.best:                    # aspiration criterion
                cands.append((fy, y))
        if cands:
            fx, x = min(cands, key=lambda c: c[0])               # best admissible move, even if worse
        if fx < best_here - 1e-12:
            best_here, since_best = fx, 0
        else:
            since_best += 1
        if since_best >= patience:
            if cur_step > 0.01:
                cur_step *= 0.5                                   # intensify around here
                since_best = 0
            else:
                x = random_point(bounds, rng)                    # diversify: jump somewhere new
                fx = obj(x)
                cur_step, since_best, best_here = step, 0, fx
                tabu.clear()


@optimizer
def cma_es(obj, bounds, rng, sigma0=0.3, lam=None, restarts=4):
    """A compact CMA-ES (mu/mu_w, lambda) with a simple restart that doubles the population."""
    n = len(bounds)
    span = (bounds[:, 1] - bounds[:, 0]).mean()
    lam0 = lam or 4 + int(3 * math.log(n))
    chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    for r in range(restarts + 1):
        lam_r = lam0 * 2 ** r                                   # IPOP: bigger population each restart
        mu = lam_r // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mueff = 1.0 / np.sum(w ** 2)
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        m = random_point(bounds, rng)
        sigma = sigma0 * span
        pc, ps = np.zeros(n), np.zeros(n)
        C, B, D = np.eye(n), np.eye(n), np.ones(n)
        gen = 0
        while True:
            Z = rng.standard_normal((lam_r, n))
            Y = (Z * D) @ B.T                                   # y_i = B D z_i  ~ N(0, C)
            Xs = m + sigma * Y
            fit = obj.many(clip(Xs, bounds))
            obj.snap(pop=clip(Xs, bounds), mean=m, sigma=sigma, C=C, fit=fit)
            idx = np.argsort(fit)[:mu]
            yw = w @ Y[idx]
            zw = w @ Z[idx]
            m = clip(m + sigma * yw, bounds)                     # move the mean (and keep it inside the box)
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (B @ zw)
            hsig = float(np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chiN < 1.4 + 2 / (n + 1))
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * yw
            rank_mu = (Y[idx].T * w) @ Y[idx]
            C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                 + cmu * rank_mu)                                # adapt the shape of the search distribution
            sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))   # adapt the step size
            C = (C + C.T) / 2
            eig, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(eig, 1e-20))
            gen += 1
            if sigma < 1e-10 * span or np.ptp(fit) < 1e-12 or D.max() / D.min() > 1e7:
                break                                            # converged or stuck: restart


@optimizer
def grey_wolf(obj, bounds, rng, n=20):
    """Grey wolf optimizer: the pack follows its three best wolves (alpha, beta, delta)."""
    d = len(bounds)
    iters = max(obj.budget // n, 1)
    X = random_point(bounds, rng, n)
    fit = obj.many(X)
    it = 0
    while True:
        order = np.argsort(fit)
        leaders = X[order[:3]]                                   # alpha, beta, delta
        obj.snap(pop=X, fit=fit, leaders=leaders)
        a = 2.0 * (1 - it / iters)                               # decreases from 2 to 0
        new = np.zeros_like(X)
        for L in leaders:
            A = a * (2 * rng.random((n, d)) - 1)                 # |A|>1: explore, |A|<1: attack
            Cc = 2 * rng.random((n, d))
            new += (L - A * np.abs(Cc * L - X)) / 3.0            # average of the three pulls
        X = clip(new, bounds)
        fit = obj.many(X)
        it += 1


@optimizer
def firefly(obj, bounds, rng, n=20, alpha=0.25, beta0=1.0, gamma=1.0, decay=0.97):
    """Firefly algorithm: dimmer fireflies (worse points) fly towards brighter ones.

    Works in the unit cube [0, 1]^d so that ``gamma`` does not depend on the function's range.
    """
    d = len(bounds)
    lo, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    to_x = lambda u: lo + u * span
    U = rng.random((n, d))
    fit = obj.many([to_x(u) for u in U])
    while True:
        obj.snap(pop=to_x(U), fit=fit)
        U_new = U.copy()
        for i in range(n):
            for j in range(n):
                if fit[j] < fit[i]:                              # j is brighter than i
                    r2 = np.sum((U[i] - U[j]) ** 2)
                    beta = beta0 * math.exp(-gamma * r2)         # attraction fades with distance
                    U_new[i] += beta * (U[j] - U_new[i]) + alpha * (rng.random(d) - 0.5)
        best_i = int(np.argmin(fit))
        U_new[best_i] += alpha * (rng.random(d) - 0.5) * 0.5     # the brightest one wanders a little
        U = np.clip(U_new, 0.0, 1.0)
        fit = obj.many([to_x(u) for u in U])
        alpha *= decay


def expected_improvement(mu, sigma, best, xi=0.01):
    """Expected improvement (for minimization) of a Gaussian prediction N(mu, sigma^2) over ``best``."""
    from scipy.stats import norm
    sigma = np.maximum(sigma, 1e-12)
    z = (best - mu - xi) / sigma
    return (best - mu - xi) * norm.cdf(z) + sigma * norm.pdf(z)


def make_gp(d, restarts=0):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(0.03, 5.0),
                                                       nu=2.5) + WhiteKernel(1e-6, (1e-9, 1e-2))
    return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=restarts, random_state=0)


@optimizer
def bayes_opt(obj, bounds, rng, n_init=None, n_cand=1500, refit_every=25, xi=0.01):
    """Bayesian optimization: Gaussian-process surrogate + expected improvement.

    Works in the unit cube.  The GP hyper-parameters are re-fitted every ``refit_every`` steps
    (re-fitting at every step costs more than the function we are optimizing!).
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.exceptions import ConvergenceWarning
    d = len(bounds)
    lo, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    n_init = n_init or max(6, 2 * d)
    U = rng.random((n_init, d))
    y = np.array([obj(lo + u * span) for u in U])
    gp, kernel = make_gp(d), None
    warnings.simplefilter("ignore", ConvergenceWarning)         # silence sklearn's optimizer chatter
    it = 0
    while True:
        if it % refit_every == 0 or kernel is None:
            gp = make_gp(d)
            gp.fit(U, y)
            kernel = gp.kernel_
        else:                                                    # cheap: keep the kernel, just add data
            gp = GaussianProcessRegressor(kernel, optimizer=None, normalize_y=True)
            gp.fit(U, y)
        cand = rng.random((n_cand, d))                           # candidates: global + around the best
        near = np.clip(U[np.argmin(y)] + rng.normal(0, 0.05, (n_cand // 3, d)), 0, 1)
        cand = np.vstack([cand, near])
        mu, sd = gp.predict(cand, return_std=True)
        u_next = cand[np.argmax(expected_improvement(mu, sd, y.min(), xi))]
        y_next = obj(lo + u_next * span)
        U, y = np.vstack([U, u_next]), np.append(y, y_next)
        it += 1


OPTIMIZERS = {
    "Random search": random_search,
    "Hill climbing": functools.partial(hill_climbing, restart_after=60),
    "Simulated annealing": simulated_annealing,
    "Genetic algorithm": genetic_algorithm,
    "DE/rand/1": functools.partial(differential_evolution, strategy="rand1bin"),
    "DE/best/1": functools.partial(differential_evolution, strategy="best1bin"),
    "PSO": pso,
    "Tabu search": tabu_search,
    "CMA-ES": cma_es,
    "Grey wolf": grey_wolf,
    "Firefly": firefly,
    "Bayesian opt.": bayes_opt,
}


# ---------------------------------------------------------------------------
# 4. travelling salesman and ant colony optimization
# ---------------------------------------------------------------------------
def make_cities(n=15, seed=3):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * 100


def dist_matrix(P):
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def tour_length(tour, D):
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def nearest_neighbour_tour(D, start=0):
    n = len(D)
    tour, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        left.remove(nxt)
    return tour


def tsp_optimal(D):
    """Exact optimum by Held-Karp dynamic programming (fine up to ~16 cities)."""
    n = len(D)
    m = n - 1                                           # cities 1..n-1 are the 'free' ones
    Dm = D[1:, 1:]
    full = 1 << m
    dp = np.full((full, m), np.inf)
    parent = np.full((full, m), -1, dtype=np.int64)
    for j in range(m):
        dp[1 << j, j] = D[0, j + 1]
    bits = np.array([1 << k for k in range(m)])
    for mask in range(1, full):
        row = dp[mask]
        if not np.isfinite(row).any():
            continue
        cand = row[:, None] + Dm                         # cand[j, k] = arrive at k from j
        best_j = cand.argmin(0)
        best_v = cand.min(0)
        for k in range(m):
            if mask & bits[k]:
                continue
            nm = mask | bits[k]
            if best_v[k] < dp[nm, k]:
                dp[nm, k] = best_v[k]
                parent[nm, k] = best_j[k]
    last_row = dp[full - 1] + D[1:, 0]
    k = int(last_row.argmin())
    length = float(last_row[k])
    tour, mask = [], full - 1
    while k >= 0:
        tour.append(k + 1)
        pk = parent[mask, k]
        mask ^= 1 << k
        k = int(pk)
    tour.append(0)
    return length, tour[::-1]


def aco_tsp(D, n_ants=15, iters=60, alpha=1.0, beta=3.0, rho=0.5, Q=100.0, seed=0, keep=None):
    """Ant System for the TSP.

    Each ant builds a tour city by city, choosing the next city with probability proportional to
    ``pheromone**alpha * (1/distance)**beta``.  After all ants finish, pheromone evaporates
    (factor ``rho``) and every ant deposits ``Q / tour_length`` on the edges it used.
    Returns best tour, best length, per-iteration best length, and snapshots of the pheromone.
    """
    rng = np.random.default_rng(seed)
    n = len(D)
    eta = 1.0 / (D + np.eye(n))                          # visibility; the +eye avoids 1/0 on the diagonal
    tau = np.ones((n, n))
    best_tour, best_len = None, np.inf
    curve, taus, bests = [], [], []
    for it in range(iters):
        tours = []
        for _ in range(n_ants):
            cur = int(rng.integers(n))
            tour, left = [cur], set(range(n)) - {cur}
            while left:
                cand = np.array(sorted(left))
                p = (tau[cur, cand] ** alpha) * (eta[cur, cand] ** beta)
                nxt = int(rng.choice(cand, p=p / p.sum()))
                tour.append(nxt)
                left.remove(nxt)
                cur = nxt
            tours.append(tour)
        lens = [tour_length(t, D) for t in tours]
        i = int(np.argmin(lens))
        if lens[i] < best_len:
            best_len, best_tour = lens[i], tours[i][:]
        tau *= (1 - rho)                                   # evaporation
        for t, L in zip(tours, lens):                      # deposit
            a, b = np.array(t), np.roll(np.array(t), -1)
            tau[a, b] += Q / L
            tau[b, a] += Q / L
        curve.append(best_len)
        if keep is None or it in keep:
            taus.append(tau.copy())
            bests.append(best_tour[:])
    return dict(tour=best_tour, length=best_len, curve=np.array(curve), taus=taus, tours=bests)


def _two_opt_moves(n):
    return [(i, j) for i in range(1, n - 1) for j in range(i + 1, n)]


def two_opt_hill(D, seed=0):
    """Hill climbing on tours: reverse a segment (a '2-opt move') whenever it shortens the tour; stop at a local optimum."""
    rng = np.random.default_rng(seed)
    n = len(D)
    tour = [0] + list(rng.permutation(np.arange(1, n)))
    cur = tour_length(tour, D)
    curve = [cur]
    improved = True
    while improved:
        improved = False
        best = (cur, None)
        for i, j in _two_opt_moves(n):
            cand = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
            L = tour_length(cand, D)
            if L < best[0] - 1e-9:
                best = (L, cand)
        if best[1] is not None:
            tour, cur, improved = best[1], best[0], True
            curve.append(cur)
    return dict(tour=tour, length=cur, curve=np.array(curve))


def tabu_tsp(D, iters=150, tenure=8, seed=0):
    """Tabu search on tours with 2-opt moves.

    Every iteration we apply the best non-tabu move, even if it makes the tour *longer*.  The
    cities at the ends of a reversed segment become tabu for ``tenure`` iterations, so the
    search cannot simply undo its last move.  Aspiration: a tabu move is allowed if it gives
    a new best tour.
    """
    rng = np.random.default_rng(seed)
    n = len(D)
    tour = [0] + list(rng.permutation(np.arange(1, n)))
    cur = tour_length(tour, D)
    best_tour, best_len = tour[:], cur
    tabu = {}                                         # (city_a, city_b) -> iteration until which it is tabu
    curve_cur, curve_best, visited = [cur], [best_len], []
    for it in range(iters):
        chosen = None
        for i, j in _two_opt_moves(n):
            key = (min(tour[i], tour[j]), max(tour[i], tour[j]))
            cand = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
            L = tour_length(cand, D)
            if tabu.get(key, -1) >= it and L >= best_len - 1e-9:
                continue                              # tabu, and not good enough to override
            if chosen is None or L < chosen[0]:
                chosen = (L, cand, key)
        if chosen is None:
            break
        cur, tour, key = chosen
        tabu[key] = it + tenure
        if cur < best_len - 1e-9:
            best_len, best_tour = cur, tour[:]
        curve_cur.append(cur)
        curve_best.append(best_len)
    return dict(tour=best_tour, length=best_len, current=np.array(curve_cur), best=np.array(curve_best))


# ---------------------------------------------------------------------------
# 5. multi-objective optimization
# ---------------------------------------------------------------------------
def zdt1(X):
    X = np.atleast_2d(X)
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    return np.column_stack([f1, g * (1 - np.sqrt(f1 / g))])


def schaffer(X):
    X = np.asarray(X, float)
    X = X if X.ndim == 1 else X[:, 0]
    return np.column_stack([X ** 2, (X - 2) ** 2])


def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_sort(F):
    """Split points into fronts (lists of indices); front 0 is the Pareto-optimal set.  Minimization."""
    F = np.asarray(F)
    n = len(F)
    le = (F[:, None, :] <= F[None, :, :]).all(-1)
    lt = (F[:, None, :] < F[None, :, :]).any(-1)
    dom = le & lt                                          # dom[i, j]: i dominates j
    count = dom.sum(0)                                     # how many dominate j
    fronts, current = [], list(np.where(count == 0)[0])
    while current:
        fronts.append(current)
        nxt = []
        for i in current:
            for j in np.where(dom[i])[0]:
                count[j] -= 1
                if count[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


def crowding_distance(F):
    """Crowding distance of the points in one front: large = isolated = worth keeping."""
    F = np.asarray(F, float)
    n, m = F.shape
    dist = np.zeros(n)
    for k in range(m):
        order = np.argsort(F[:, k])
        rng_k = F[order[-1], k] - F[order[0], k]
        dist[order[0]] = dist[order[-1]] = np.inf
        if rng_k > 0:
            dist[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / rng_k
    return dist


def hypervolume_2d(F, ref):
    """Area dominated by a 2-objective front up to the reference point (bigger is better)."""
    F = np.asarray(F, float)
    F = F[(F < np.asarray(ref)).all(axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0])]
    hv, best_f2 = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < best_f2:
            hv += (ref[0] - f1) * (best_f2 - f2)
            best_f2 = f2
    return float(hv)


def _rank_and_crowd(F):
    fronts = non_dominated_sort(F)
    rank, crowd = np.zeros(len(F), int), np.zeros(len(F))
    for r, fr in enumerate(fronts):
        rank[fr] = r
        crowd[fr] = crowding_distance(F[fr])
    return fronts, rank, crowd


def nsga2(problem, bounds, pop=60, gens=100, seed=0, eta_c=15, eta_m=20, p_cross=0.9, keep=None):
    """NSGA-II from scratch.  ``problem(X)`` maps an (n, d) array to an (n, m) array to *minimize*.

    Returns the final population ``X``, objectives ``F`` and ``fronts`` (objective snapshots per generation).
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(bounds)
    X = random_point(bounds, rng, pop)
    F = problem(X)
    fronts_hist = []
    for g in range(gens + 1):
        _, rank, crowd = _rank_and_crowd(F)
        if keep is None or g in keep:
            fronts_hist.append((g, F.copy()))
        if g == gens:
            break
        # 1. binary tournament selection: lower rank wins, ties broken by larger crowding distance
        def pick():
            i, j = rng.integers(0, pop, 2)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] >= crowd[j] else j
        parents = np.array([[pick(), pick()] for _ in range(pop)])
        # 2. simulated binary crossover (SBX) and polynomial mutation
        P1, P2 = X[parents[:, 0]], X[parents[:, 1]]
        u = rng.random((pop, d))
        beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        do = (rng.random((pop, 1)) < p_cross)
        C = np.where(do, 0.5 * ((1 + beta) * P1 + (1 - beta) * P2), P1)
        u = rng.random((pop, d))
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
        mutate = rng.random((pop, d)) < 1.0 / d
        C = np.clip(C + mutate * delta * (hi - lo), lo, hi)
        FC = problem(C)
        # 3. environmental selection: merge parents + children, keep the best ``pop`` by (rank, crowding)
        XA, FA = np.vstack([X, C]), np.vstack([F, FC])
        fr_all = non_dominated_sort(FA)
        chosen = []
        for fr in fr_all:
            if len(chosen) + len(fr) <= pop:
                chosen += list(fr)
            else:
                cd = crowding_distance(FA[fr])
                need = pop - len(chosen)
                chosen += [fr[i] for i in np.argsort(-cd)[:need]]
                break
        X, F = XA[chosen], FA[chosen]
    return dict(X=X, F=F, history=fronts_hist)


def zdt1_front(n=200):
    f1 = np.linspace(0, 1, n)
    return np.column_stack([f1, 1 - np.sqrt(f1)])


# ---------------------------------------------------------------------------
# 6. plotting and animation helpers
# ---------------------------------------------------------------------------
def _grid(tf, n=120, lim=None):
    lo, hi = (tf.lo, tf.hi) if lim is None else lim
    g = np.linspace(lo, hi, n)
    XX, YY = np.meshgrid(g, g)
    ZZ = tf.f(np.stack([XX, YY], axis=-1))
    return XX, YY, ZZ


def plot_contour(ax, tf, n=120, levels=25, log=False, cmap="viridis", mark_optimum=True):
    XX, YY, ZZ = _grid(tf, n)
    Z = np.log10(ZZ + 1e-3) if log else ZZ
    ax.contourf(XX, YY, Z, levels=levels, cmap=cmap, alpha=0.85)
    if mark_optimum:
        ax.plot(tf.x_star, tf.x_star, marker="*", color="white", mec="black", ms=11, ls="", zorder=5)
    ax.set_xlim(tf.lo, tf.hi)
    ax.set_ylim(tf.lo, tf.hi)
    ax.set_aspect("equal")
    return ax


def plot_surface(ax, tf, n=70, log=False, cmap="viridis"):
    XX, YY, ZZ = _grid(tf, n)
    Z = np.log10(ZZ + 1e-3) if log else ZZ
    ax.plot_surface(XX, YY, Z, cmap=cmap, linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    return ax


def plot_convergence(ax, curves, labels=None, logy=True, title=None):
    """curves: dict name -> array (n_seeds, budget) or (budget,) of best-so-far values."""
    for i, (name, c) in enumerate(curves.items()):
        c = np.atleast_2d(c)
        med = np.median(c, axis=0)
        x = np.arange(1, len(med) + 1)
        ax.plot(x, med, label=name, lw=1.8)
        if len(c) > 1:
            ax.fill_between(x, c.min(0), c.max(0), alpha=0.12)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("function evaluations")
    ax.set_ylabel("best value so far")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    return ax


def _draw_panel(ax, tf, p, log=True):
    ax.clear()
    plot_contour(ax, tf, n=90, levels=18, log=log, cmap="Blues_r")
    for xy, color in p.get("paths", []):
        xy = np.asarray(xy)
        if len(xy) > 1:
            ax.plot(xy[:, 0], xy[:, 1], "-", color=color, lw=1.0, alpha=0.8, zorder=3)
    if p.get("arrows") is not None:
        a, b = p["arrows"]
        for u, v in zip(a, b):
            ax.annotate("", xy=v, xytext=u, arrowprops=dict(arrowstyle="->", color="0.25", lw=0.8), zorder=3)
    if p.get("ghost") is not None:
        g = np.asarray(p["ghost"])
        ax.scatter(g[:, 0], g[:, 1], s=14, facecolors="none", edgecolors="tab:orange", lw=1.0, zorder=4)
    if p.get("points") is not None:
        pts = np.asarray(p["points"])
        ax.scatter(pts[:, 0], pts[:, 1], s=p.get("size", 22), c=p.get("color", "crimson"),
                   edgecolors="white", linewidths=0.5, zorder=5)
    if p.get("ellipse") is not None:
        from matplotlib.patches import Ellipse
        c, cov, s = p["ellipse"]
        w, V = np.linalg.eigh(cov)
        ang = math.degrees(math.atan2(V[1, 1], V[0, 1]))
        for k, ls in ((1, "-"), (2, ":")):
            ax.add_patch(Ellipse(c, 2 * k * s * math.sqrt(max(w[1], 1e-30)), 2 * k * s * math.sqrt(max(w[0], 1e-30)),
                                 angle=ang, fill=False, ec="black", lw=1.6, ls=ls, zorder=6))
    if p.get("best") is not None:
        b = np.asarray(p["best"])
        ax.plot(b[0], b[1], marker="D", color="gold", mec="black", ms=7, ls="", zorder=7)
    ax.set_title(p.get("title", ""), fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def animate_2d(name, tf, frames, fps=5, size=(4.4, 4.0), dpi=70, log=True, colors=48):
    """Animate frames on a 2-D contour map.

    ``frames`` is a list; each item is a dict (one panel) or a list of dicts (several panels).
    Dict keys: points, best, title, paths [(xy, colour)], arrows (from, to), ghost, ellipse (centre, cov, sigma).
    """
    from matplotlib.animation import FuncAnimation
    frames = [f if isinstance(f, (list, tuple)) else [f] for f in frames]
    k = len(frames[0])
    fig, axes = plt.subplots(1, k, figsize=(size[0] * k, size[1]))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.05)

    def draw(i):
        for ax, p in zip(axes, frames[i]):
            _draw_panel(ax, tf, p, log=log)
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    return save_gif(anim, name, fps=fps, dpi=dpi, colors=colors)


def animate_front(name, history, true_front, fps=5, size=(4.6, 3.8), dpi=70, xlim=(0, 1.05), ylim=(0, 6.5), title="NSGA-II"):
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=size)

    def draw(i):
        ax.clear()
        g, F = history[i]
        ax.plot(true_front[:, 0], true_front[:, 1], "-", color="tab:green", lw=2, label="true Pareto front")
        fr0 = non_dominated_sort(F)[0]
        mask = np.zeros(len(F), bool)
        mask[fr0] = True
        ax.scatter(F[~mask, 0], F[~mask, 1], s=14, c="0.6", label="dominated")
        ax.scatter(F[mask, 0], F[mask, 1], s=20, c="crimson", edgecolors="white", linewidths=0.4, label="first front")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("f1 (minimize)")
        ax.set_ylabel("f2 (minimize)")
        ax.set_title(f"{title}: generation {g}", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        return []

    anim = FuncAnimation(fig, draw, frames=len(history), blit=False)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.14)
    return save_gif(anim, name, fps=fps, dpi=dpi)


def plot_tour(ax, P, tour, title="", color="tab:blue", lw=2, label_cities=True):
    t = list(tour) + [tour[0]]
    ax.plot(P[t, 0], P[t, 1], "-", color=color, lw=lw, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=60, c="white", edgecolors="black", zorder=3)
    if label_cities:
        for i, (x, y) in enumerate(P):
            ax.text(x, y, str(i), ha="center", va="center", fontsize=7, zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_pheromone(ax, P, tau, tour=None, title=""):
    n = len(P)
    t = tau.copy()
    np.fill_diagonal(t, 0)
    mx = t.max()
    for i in range(n):
        for j in range(i + 1, n):
            w = t[i, j] / mx
            if w > 0.04:
                ax.plot(P[[i, j], 0], P[[i, j], 1], "-", color="tab:red", lw=0.4 + 5.0 * w, alpha=min(1, 0.15 + w), zorder=1)
    if tour is not None:
        tt = list(tour) + [tour[0]]
        ax.plot(P[tt, 0], P[tt, 1], "--", color="black", lw=1, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=45, c="white", edgecolors="black", zorder=3)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def animate_aco(name, P, taus, tours, curve_idx, D, opt_len=None, fps=4, dpi=70):
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(4.6, 4.2))

    def draw(i):
        ax.clear()
        L = tour_length(tours[i], D)
        plot_pheromone(ax, P, taus[i], tours[i], title=f"ACO iteration {curve_idx[i] + 1}: best tour {L:.0f}"
                       + (f" (optimum {opt_len:.0f})" if opt_len else ""))
        return []

    anim = FuncAnimation(fig, draw, frames=len(taus), blit=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02)
    return save_gif(anim, name, fps=fps, dpi=dpi)


# ---------------------------------------------------------------------------
# 7. chemistry: Lennard-Jones clusters and molecular torsions
# ---------------------------------------------------------------------------
# Global-minimum energies of Lennard-Jones clusters (reduced units, Cambridge Cluster Database).
LJ_KNOWN = {3: -3.0, 4: -6.0, 5: -9.103852, 6: -12.712062, 7: -16.505384, 8: -19.821489, 13: -44.326801}


def lj_energy(x):
    """Total Lennard-Jones energy  sum 4 (r^-12 - r^-6)  of atoms given as a flat vector (3N,)."""
    P = np.asarray(x, float).reshape(-1, 3)
    diff = P[:, None, :] - P[None, :, :]
    r2 = (diff ** 2).sum(-1)
    iu = np.triu_indices(len(P), 1)
    inv6 = 1.0 / np.maximum(r2[iu], 1e-4) ** 3
    return float(np.sum(4.0 * (inv6 ** 2 - inv6)))


def lj_energy_capped(x, cap=1e4):
    """Same energy, but atoms that overlap cannot send it to astronomically large values."""
    return min(lj_energy(x), cap)


def lj_grad(x):
    P = np.asarray(x, float).reshape(-1, 3)
    diff = P[:, None, :] - P[None, :, :]
    r2 = (diff ** 2).sum(-1) + np.eye(len(P))
    inv2 = 1.0 / np.maximum(r2, 1e-4)
    inv6 = inv2 ** 3
    coef = (-48.0 * inv6 ** 2 + 24.0 * inv6) * inv2
    np.fill_diagonal(coef, 0.0)
    return (coef[:, :, None] * diff).sum(1).ravel()


def lj_box(n_atoms):
    """Half-width of the cube in which atoms are searched for."""
    return 0.9 * n_atoms ** (1 / 3) + 0.3


def lj_polish(x):
    """Local refinement with L-BFGS (this is what turns a rough cluster into a tidy one)."""
    from scipy.optimize import minimize
    r = minimize(lj_energy, x, jac=lj_grad, method="L-BFGS-B", options=dict(maxiter=500))
    return r.x, float(r.fun)


def plot_cluster(ax, x, title="", bond=1.3, elev=18, azim=35):
    P = np.asarray(x, float).reshape(-1, 3)
    P = P - P.mean(0)
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if D[i, j] < bond:
                ax.plot(*P[[i, j]].T, "-", color="0.45", lw=1)
    ax.scatter(*P.T, s=120, c="tab:blue", edgecolors="black", depthshade=True)
    lim = max(2.2, np.abs(P).max() * 1.05)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=9)


def animate_cluster(name, snapshots, e_known=None, fps=4, dpi=70):
    """snapshots: list of (label, x) -- the best cluster at several moments of a search."""
    from matplotlib.animation import FuncAnimation
    fig = plt.figure(figsize=(4.4, 4.2))
    ax = fig.add_subplot(111, projection="3d")

    def draw(i):
        ax.clear()
        label, x = snapshots[i]
        e = lj_energy(x)
        t = f"{label}\nE = {e:.3f}" + (f"   (global minimum {e_known:.3f})" if e_known else "")
        plot_cluster(ax, x, t, azim=35 + 4 * i)
        return []

    anim = FuncAnimation(fig, draw, frames=len(snapshots), blit=False)
    return save_gif(anim, name, fps=fps, dpi=dpi)


class TorsionProblem:
    """MMFF energy of a small molecule as a function of its rotatable-bond torsion angles (degrees).

    The molecule is embedded once; every energy call rotates the torsions of a *copy* of that
    geometry and asks RDKit's MMFF94 force field for the energy (no relaxation), so the
    landscape is a periodic function of a handful of angles -- ideal for global optimizers.
    """

    def __init__(self, smiles, seed=7):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        self.smiles = smiles
        mol0 = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol0)
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        self.mol = mol
        self.props = AllChem.MMFFGetMoleculeProperties(mol)
        self.ff = AllChem.MMFFGetMoleculeForceField(mol, self.props)
        patt = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")   # every single, non-ring bond between non-terminal atoms
        self.torsions = []
        for a, b in mol0.GetSubstructMatches(patt):
            i = self._neighbour(mol, a, b)
            l = self._neighbour(mol, b, a)
            self.torsions.append((i, a, b, l))
        self.base = Chem.Conformer(mol.GetConformer())
        self.n_torsions = len(self.torsions)
        self.bounds = np.tile([-180.0, 180.0], (self.n_torsions, 1))

    @staticmethod
    def _neighbour(mol, atom, other):
        nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(atom).GetNeighbors() if n.GetIdx() != other]
        heavy = [i for i in nbrs if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
        return (heavy or nbrs)[0]

    def _pose(self, angles):
        from rdkit import Chem
        from rdkit.Chem import rdMolTransforms as T
        conf = Chem.Conformer(self.base)
        for (i, a, b, l), ang in zip(self.torsions, angles):
            T.SetDihedralDeg(conf, i, a, b, l, float(ang))
        return conf

    def base_angles(self):
        """Torsion angles (degrees) of the starting, MMFF-minimized geometry."""
        from rdkit.Chem import rdMolTransforms as T
        return [T.GetDihedralDeg(self.base, i, a, b, l) for (i, a, b, l) in self.torsions]

    def energy(self, angles, cap=1e4):
        conf = self._pose(angles)
        e = self.ff.CalcEnergy(conf.GetPositions().ravel().tolist())
        return float(min(e, cap))

    def relaxed_energy(self, angles):
        """Set the torsions, then let MMFF relax *everything* and return the energy (kcal/mol)."""
        from rdkit import Chem
        from rdkit.Chem import AllChem
        m = Chem.Mol(self.mol)
        m.RemoveAllConformers()
        m.AddConformer(self._pose(angles), assignId=True)
        AllChem.MMFFOptimizeMolecule(m, maxIters=5000)
        props = AllChem.MMFFGetMoleculeProperties(m)
        return float(AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy()), m

    def rdkit_baseline(self, n_confs=300, seed=11):
        """RDKit's own answer: embed many conformers (ETKDG) and minimize each with MMFF."""
        from rdkit import Chem
        from rdkit.Chem import AllChem
        m = Chem.Mol(self.mol)
        m.RemoveAllConformers()
        cids = AllChem.EmbedMultipleConfs(m, n_confs, randomSeed=seed)
        res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=5000)
        energies = np.array([e for _, e in res])
        return energies, m, list(cids)


# ---------------------------------------------------------------------------
# 8. chemistry: genetic algorithm on molecules
# ---------------------------------------------------------------------------
SEED_SMILES = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "hexanoic acid": "CCCCCC(=O)O",
}
_FRAGMENTS = ["C", "CC", "O", "N", "F", "Cl", "OC", "C(=O)O", "C(=O)N", "C#N", "C(F)(F)F", "c1ccccc1", "c1ccncc1", "C1CCNCC1"]
_ATOM_CHOICES = [6, 7, 8, 9, 16, 17]
_BAD = None


def _bad_patterns():
    global _BAD
    if _BAD is None:
        from rdkit import Chem
        _BAD = [Chem.MolFromSmarts(s) for s in
                ["[#7]-[#7]", "[#7]-[#8]", "[#8]-[#8]", "[#16]-[#16]", "[#7]-[#16]", "[#8]-[#16]",
                 "[r3]", "[r4]", "[Cl,F]-[!#6]", "[#6]=[#6]=[#6]", "[#6]#[#6]-[#6]=[#6]"]]
    return _BAD


def sensible(mol, max_heavy=32):
    """Cheap sanity filter so the GA does not 'win' with chemically silly molecules."""
    from rdkit import Chem
    if mol is None or mol.GetNumHeavyAtoms() < 5 or mol.GetNumHeavyAtoms() > max_heavy:
        return False
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    return not any(mol.HasSubstructMatch(p) for p in _bad_patterns())


def _clean(rw):
    from rdkit import Chem
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        m = Chem.MolFromSmiles(Chem.MolToSmiles(m))
        return m if sensible(m) else None
    except Exception:
        return None


def quiet_rdkit():
    """Random edits often produce impossible valences; RDKit would print each failure, so mute its log."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def similarity_to(smiles, radius=2, n_bits=2048):
    """Return a function mol -> Tanimoto similarity to ``smiles`` (Morgan fingerprints)."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    ref = gen.GetFingerprint(Chem.MolFromSmiles(smiles))
    return lambda m: DataStructs.TanimotoSimilarity(ref, gen.GetFingerprint(m))


def mutate_mol(mol, rng):
    """One random edit: change an atom, change a bond, remove a leaf atom, or attach a small fragment."""
    from rdkit import Chem
    for _ in range(20):
        rw = Chem.RWMol(mol)
        kind = rng.choice(["atom", "bond", "remove", "add", "add"])
        n = rw.GetNumAtoms()
        if kind == "atom":
            a = rw.GetAtomWithIdx(int(rng.integers(n)))
            if a.GetIsAromatic():
                continue
            a.SetAtomicNum(int(rng.choice(_ATOM_CHOICES)))
        elif kind == "bond":
            bonds = [b for b in rw.GetBonds() if not b.GetIsAromatic() and not b.IsInRing()]
            if not bonds:
                continue
            b = bonds[int(rng.integers(len(bonds)))]
            order = {Chem.BondType.SINGLE: Chem.BondType.DOUBLE, Chem.BondType.DOUBLE: Chem.BondType.SINGLE}
            if b.GetBondType() not in order:
                continue
            b.SetBondType(order[b.GetBondType()])
        elif kind == "remove":
            leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1]
            if not leaves:
                continue
            rw.RemoveAtom(int(rng.choice(leaves)))
        else:
            frag = Chem.MolFromSmiles(str(rng.choice(_FRAGMENTS)))
            sites = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0 and not a.GetIsAromatic()
                     or (a.GetIsAromatic() and a.GetTotalNumHs() > 0)]
            if not sites:
                continue
            site = int(rng.choice(sites))
            combo = Chem.RWMol(Chem.CombineMols(rw, frag))
            combo.AddBond(site, n, Chem.BondType.SINGLE)
            rw = combo
        m = _clean(rw)
        if m is not None:
            return m
    return None


def _split_at_bond(mol, bond_idx):
    """Cut an acyclic bond: return (fragment_a, attach_a, fragment_b, attach_b) as RWMols with atom indices."""
    from rdkit import Chem
    b = mol.GetBondWithIdx(bond_idx)
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    rw = Chem.RWMol(mol)
    rw.RemoveBond(i, j)
    frags = Chem.GetMolFrags(rw, asMols=False)
    side_i = next(f for f in frags if i in f)
    side_j = next(f for f in frags if j in f)
    return side_i, i, side_j, j


def crossover_mol(m1, m2, rng):
    """Cut each parent at a random chain bond and join one piece of each (a toy 'BRICS-like' crossover)."""
    from rdkit import Chem
    def cuttable(m):
        return [b.GetIdx() for b in m.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
                and m.GetAtomWithIdx(b.GetBeginAtomIdx()).GetDegree() > 1 or False]
    for _ in range(20):
        c1 = [b for b in cuttable(m1) if not m1.GetBondWithIdx(b).IsInRing()]
        c2 = [b for b in cuttable(m2) if not m2.GetBondWithIdx(b).IsInRing()]
        if not c1 or not c2:
            return None
        s1, a1, t1, b1 = _split_at_bond(m1, int(rng.choice(c1)))
        s2, a2, t2, b2 = _split_at_bond(m2, int(rng.choice(c2)))
        keep1, att1 = (s1, a1) if rng.random() < 0.5 else (t1, b1)
        keep2, att2 = (s2, a2) if rng.random() < 0.5 else (t2, b2)
        def sub(m, keep, att):
            em = Chem.RWMol(m)
            for idx in sorted(set(range(m.GetNumAtoms())) - set(keep), reverse=True):
                em.RemoveAtom(idx)
            new_att = sorted(keep).index(att)
            return em, new_att
        e1, n1 = sub(m1, keep1, att1)
        e2, n2 = sub(m2, keep2, att2)
        combo = Chem.RWMol(Chem.CombineMols(e1, e2))
        combo.AddBond(n1, e1.GetNumAtoms() + n2, Chem.BondType.SINGLE)
        m = _clean(combo)
        if m is not None:
            return m
    return None


def qed_logp_score(mol, lo=1.0, hi=3.5, weight=0.15):
    """Fitness = QED minus a penalty when logP leaves the window [lo, hi]."""
    from rdkit.Chem import QED, Crippen
    q = QED.qed(mol)
    lp = Crippen.MolLogP(mol)
    pen = max(0.0, lo - lp) + max(0.0, lp - hi)
    return q - weight * pen, q, lp


def molecule_ga(seeds, score, pop=30, gens=20, seed=0, p_cross=0.4, elite=3, hard_filter=None):
    """A small GA on molecules.  ``score(mol)`` returns (fitness, ...extra).  Maximizes fitness.

    Returns best molecule, history of best/mean fitness, and a dict smiles -> score info of everything tried.
    """
    from rdkit import Chem
    quiet_rdkit()
    rng = np.random.default_rng(seed)
    seen = {}

    def evaluate(m):
        smi = Chem.MolToSmiles(m)
        if smi not in seen:
            seen[smi] = score(m)
        return smi, seen[smi]

    P = [Chem.MolFromSmiles(s) for s in seeds]
    while len(P) < pop:                                  # fill the first generation with mutants of the seeds
        m = mutate_mol(P[int(rng.integers(len(seeds)))], rng)
        if m is not None:
            P.append(m)
    best_hist, mean_hist, pops = [], [], []
    for g in range(gens + 1):
        fits = np.array([evaluate(m)[1][0] for m in P])
        best_hist.append(float(fits.max()))
        mean_hist.append(float(fits.mean()))
        pops.append([Chem.MolToSmiles(m) for m in P])
        if g == gens:
            break
        order = np.argsort(-fits)
        new = [P[i] for i in order[:elite]]                  # elitism
        names = {Chem.MolToSmiles(m) for m in new}
        tries = 0
        while len(new) < pop and tries < 400:
            tries += 1
            i = max(rng.integers(0, pop, 3), key=lambda k: fits[k])      # tournament of 3
            if rng.random() < p_cross:
                j = max(rng.integers(0, pop, 3), key=lambda k: fits[k])
                child = crossover_mol(P[i], P[j], rng)
            else:
                child = mutate_mol(P[i], rng)
            if child is None:
                continue
            smi = Chem.MolToSmiles(child)
            if smi in names:                                  # keep the population diverse
                continue
            if hard_filter is not None and not hard_filter(child):
                continue
            names.add(smi)
            new.append(child)
        P = new
    best_smi = max(seen, key=lambda s: seen[s][0])
    return dict(best=best_smi, best_hist=best_hist, mean_hist=mean_hist, seen=seen, pops=pops)


def molecule_nsga2(seeds, objectives, pop=30, gens=20, seed=0, p_cross=0.4, hard_filter=None):
    """NSGA-II-style GA on molecules.  ``objectives(mol)`` returns a tuple to MAXIMIZE."""
    from rdkit import Chem
    quiet_rdkit()
    rng = np.random.default_rng(seed)
    cache = {}

    def ev(m):
        smi = Chem.MolToSmiles(m)
        if smi not in cache:
            cache[smi] = np.array(objectives(m), float)
        return smi, cache[smi]

    P = {}
    for s in seeds:
        m = Chem.MolFromSmiles(s)
        P[Chem.MolToSmiles(m)] = m
    tries = 0
    while len(P) < pop and tries < 2000:
        tries += 1
        base = list(P.values())[int(rng.integers(len(P)))]
        m = mutate_mol(base, rng)
        if m is not None and (hard_filter is None or hard_filter(m)):
            P[Chem.MolToSmiles(m)] = m
    hist = []
    for g in range(gens + 1):
        smis = list(P)
        F = -np.array([ev(P[s])[1] for s in smis])                      # minimize the negatives
        hist.append((g, -F.copy()))
        if g == gens:
            break
        _, rank, crowd = _rank_and_crowd(F)
        def pick():
            i, j = rng.integers(0, len(smis), 2)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] >= crowd[j] else j
        kids = {}
        tries = 0
        while len(kids) < pop and tries < 600:
            tries += 1
            a = P[smis[pick()]]
            child = crossover_mol(a, P[smis[pick()]], rng) if rng.random() < p_cross else mutate_mol(a, rng)
            if child is None or (hard_filter is not None and not hard_filter(child)):
                continue
            kids[Chem.MolToSmiles(child)] = child
        merged = {**P, **kids}
        msmis = list(merged)
        FA = -np.array([ev(merged[s])[1] for s in msmis])
        chosen = []
        for fr in non_dominated_sort(FA):
            if len(chosen) + len(fr) <= pop:
                chosen += list(fr)
            else:
                cd = crowding_distance(FA[fr])
                chosen += [fr[i] for i in np.argsort(-cd)[:pop - len(chosen)]]
                break
        P = {msmis[i]: merged[msmis[i]] for i in chosen}
    smis = list(P)
    F = np.array([ev(P[s])[1] for s in smis])
    front = non_dominated_sort(-F)[0]
    return dict(smiles=smis, F=F, front=[smis[i] for i in front], F_front=F[front], history=hist, cache=cache)
