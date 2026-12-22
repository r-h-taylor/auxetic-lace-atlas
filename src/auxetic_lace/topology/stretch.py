"""Follow the opening and closing of a net at large stretch, with rigid struts and flexing joints."""
import numpy as np

from .nets import dart_angles, strut_vectors


def _clearance(net, d):
    th = dart_angles(net, d)
    full = np.where(th < -1e-9, th + 2 * np.pi, th)
    gap = np.inf
    for f in net["faces"]:
        E = np.array([d[net["eid"][x]] * net["sg"][x] for x in f])
        X = np.cumsum(E, 0) - E
        for i in range(len(f)):
            for j in range(len(f)):
                if j == i or (j + 1) % len(f) == i:
                    continue
                w = X[i] - X[j]
                t = min(1, max(0, E[j] @ w / (E[j] @ E[j])))
                gap = min(gap, np.hypot(*(w - t * E[j])))
    return full.min(), gap, abs(full.reshape(-1, 4).sum(1) - 2 * np.pi).max()


def follow(net, p, L, min_gap=0.12, min_angle_deg=12.0, nu_limit=-0.8, step=0.01, max_steps=600):
    """Open and close a net that has one way to move.

    Each direction ends when nu in the worst direction rises above ``nu_limit``, a joint comes within ``min_gap`` of
    another strut, or an angle falls below ``min_angle_deg``. Returns (states, index of the starting state); each state
    has the mean linear stretch relative to the start, nu_worst, and the positions p and cell L.
    """
    n, I, J, H = net["n"], net["I"], net["J"], net["H"]
    p, L = np.asarray(p, float), np.asarray(L, float)
    c, s = L[0] / np.hypot(*L[0])
    R = np.array([[c, -s], [s, c]])
    p, L = (p - p[0]) @ R, L @ R
    length2 = (strut_vectors(net, p, L) ** 2).sum(1)

    def unpack(x):
        return np.r_[[[0, 0]], x[:2 * n - 2].reshape(-1, 2)], np.array([[x[-3], 0], [x[-2], x[-1]]])

    def constraints(x):
        d = strut_vectors(net, *unpack(x))
        A = np.zeros((2 * n, 2 * n + 1))
        for e, (i, j) in enumerate(zip(I, J)):
            if j:
                A[e, 2 * j - 2:2 * j] += 2 * d[e]
            if i:
                A[e, 2 * i - 2:2 * i] -= 2 * d[e]
            A[e, -3:] = 2 * d[e, 0] * H[e, 0], 2 * d[e, 0] * H[e, 1], 2 * d[e, 1] * H[e, 1]
        return A, (d * d).sum(1) - length2

    def strain_rate(x, v):
        G = np.linalg.solve(unpack(x)[1], np.array([[v[-3], 0], [v[-2], v[-1]]]))
        return np.linalg.eigvalsh((G + G.T) / 2)

    tangent = lambda x: np.linalg.svd(constraints(x)[0])[2][-1]
    start = np.r_[p[1:].ravel(), L[0, 0], L[1, 0], L[1, 1]]
    runs, ends = [], {}
    for name, sign in (("close", -1), ("open", 1)):
        x, run = start.copy(), []
        v = tangent(x)
        v = v * np.sign(strain_rate(x, v).sum()) * sign
        ends[name] = "steps"
        for _ in range(max_steps):
            e = strain_rate(x, v) * sign
            nu = -e.min() / e.max() if e.max() > 0 else np.inf
            q, M = unpack(x)
            angle, gap, bad = _clearance(net, strut_vectors(net, q, M))
            run.append(dict(stretch=float(np.sqrt(np.linalg.det(M) / np.linalg.det(L)) - 1), nu_worst=float(nu), p=q, L=M))
            if nu > nu_limit:
                ends[name] = "nu"
                break
            if angle < np.radians(min_angle_deg) or bad > 1e-6:
                ends[name] = "angle"
                break
            if gap < min_gap:
                ends[name] = "contact"
                break
            y = x + step * v
            for _ in range(8):
                A, r = constraints(y)
                y = y + np.linalg.lstsq(np.r_[A, [v]], -np.r_[r, (y - x) @ v - step], rcond=None)[0]
                if abs(r).max() < 1e-12:
                    break
            if abs(constraints(y)[1]).max() > 1e-8:
                ends[name] = "locked"
                break
            w = tangent(y)
            x, v = y, w * np.sign(w @ v)
        runs.append(run)
    closing, opening = runs
    return closing[::-1] + opening[1:], len(closing) - 1, ends
