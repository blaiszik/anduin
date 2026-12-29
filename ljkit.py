"""Lennard-Jones clusters: energy, local minimizer, basin hopping. numpy only.
Units: epsilon = sigma = 1. count = number of energy+gradient evaluations."""
import numpy as np

def energy_grad(x, cutoff=None):
    p = x.reshape(-1, 3); d = p[:, None] - p[None]; r2 = (d**2).sum(-1); np.fill_diagonal(r2, np.inf)
    i6 = 1.0 / r2**3
    if cutoff: i6 = np.where(r2 < cutoff**2, i6, 0.0)
    e = 2.0 * (i6**2 - i6).sum()
    g = (-24.0 * (2 * i6**2 - i6) / r2)[..., None] * d
    return e, g.sum(1).ravel()

def minimize(x, cutoff=None, tol=1e-6, maxit=600, m=8):
    """L-BFGS with a step cap. Returns x, energy, evaluations."""
    e, g = energy_grad(x, cutoff); S, Y, n = [], [], 1
    for _ in range(maxit):
        if np.abs(g).max() < tol: break
        q = g.copy(); al = []
        for s, y in zip(S[::-1], Y[::-1]):
            a = s @ q / (y @ s); al.append(a); q -= a * y
        q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 0.01
        for (s, y), a in zip(zip(S, Y), al[::-1]): q += s * (a - (y @ q) / (y @ s))
        step = -q
        if step @ g > 0: step = -g * 0.01
        big = np.abs(step).max(); step *= min(1.0, 0.3 / big) if big > 0 else 1
        for _ in range(12):
            e2, g2 = energy_grad(x + step, cutoff); n += 1
            if e2 < e + 1e-10: break
            step *= 0.3
        s, y = step, g2 - g
        if s @ y > 1e-12: S.append(s); Y.append(y); S, Y = S[-m:], Y[-m:]
        x, e, g = x + step, e2, g2
    return x, e, n

def random_start(n, rng):
    r = 0.7 * n ** (1 / 3); p = rng.normal(size=(n, 3)); p /= np.linalg.norm(p, axis=1)[:, None]
    return (p * r * rng.random((n, 1)) ** (1 / 3)).ravel()

def shake(x, rng, size=0.36):            # move every atom a little
    return x + rng.uniform(-size, size, x.shape)

def relocate(x, rng, k=1):               # move the k worst-bound atoms to the surface
    p = x.reshape(-1, 3).copy(); d = np.linalg.norm(p[:, None] - p[None], axis=-1); np.fill_diagonal(d, np.inf)
    b = (d**-12 - d**-6).sum(1); c = p.mean(0); R = np.linalg.norm(p - c, axis=1).max()
    for i in np.argsort(b)[-k:]:
        v = rng.normal(size=3); p[i] = c + v / np.linalg.norm(v) * R
    return p.ravel()

def hop(n, move, target, rng, max_evals=40000, T=0.8, cutoff=None, tol=1e-3):
    """Basin hopping until energy <= target + tol. Returns found, evaluations, best energy, best x."""
    x, e, used = minimize(random_start(n, rng), cutoff); best, bx = e, x
    while used < max_evals and best > target + tol:
        y, f, k = minimize(move(x, rng), cutoff); used += k
        p = y.reshape(-1, 3)
        if np.linalg.norm(p - p.mean(0), axis=1).max() > 1.6 * n ** (1 / 3): continue   # evaporated
        if f < e or rng.random() < np.exp(-(f - e) / T): x, e = y, f
        if e < best: best, bx = e, x
    return best <= target + tol, used, best, bx
