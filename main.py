import bisect
import json
import math
import os
from statistics import median


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def split_active(t, v):
    """Return indices of active readings, dropping a low inactive floor cluster."""
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    lv = [math.log(v[i]) for i in order]
    gaps = sorted(
        ((lv[k] - lv[k - 1], k) for k in range(2, n - 2)), reverse=True
    )
    total_span = max(t) - min(t)
    for gap, k in gaps:
        if gap < math.log(1.45):
            break
        lower = order[:k]
        upper = order[k:]
        lower_max = v[lower[-1]]
        upper_med = median([v[i] for i in upper])
        if lower_max > 0.5 * upper_med:
            continue
        lt = [t[i] for i in lower]
        ut = [t[i] for i in upper]
        # An elevation (spike) sitting in the middle with many lower
        # readings on both sides is not a floor split.
        before = sum(1 for x in lt if x < min(ut))
        after = sum(1 for x in lt if x > max(ut))
        contained = (
            before >= 5
            and after >= 5
            and (max(ut) - min(ut)) < 0.6 * total_span
        )
        if contained:
            continue
        separated = max(lt) < min(ut) or max(ut) < min(lt)
        if lower_max < 0.25 or gap >= math.log(4.0) or not separated:
            return sorted(upper)
    return list(range(n))


def find_glitches(y):
    """Flag isolated readings whose neighbours on both sides agree elsewhere."""
    n = len(y)
    g = [False] * n
    for i in range(n):
        left = [y[j] for j in range(max(0, i - 3), i)]
        right = [y[j] for j in range(i + 1, min(n, i + 4))]
        if left and right:
            lm = median(left)
            rm = median(right)
            if abs(lm - rm) < 0.3 and abs(y[i] - (lm + rm) / 2.0) > 0.42:
                g[i] = True
        elif i == 0 and n > 2:
            if abs(y[0] - y[1]) > 0.9 and abs(y[1] - y[2]) < 0.35:
                g[0] = True
        elif i == n - 1 and n > 2:
            if abs(y[-1] - y[-2]) > 0.9 and abs(y[-2] - y[-3]) < 0.35:
                g[-1] = True
    return g


def make_bins(t, y):
    """Aggregate into at most ~180 time bins; return (bt, by)."""
    n = len(t)
    if n == 0:
        return [], []
    span = t[-1] - t[0]
    if span <= 0 or n <= 40:
        return list(t), list(y)
    width = span / 120.0
    bt = []
    by = []
    i = 0
    while i < n:
        j = i
        edge = t[0] + width * (int((t[i] - t[0]) / width) + 1)
        while j < n and t[j] < edge:
            j += 1
        if j == i:
            j = i + 1
        bt.append(median(t[i:j]))
        by.append(median(y[i:j]))
        i = j
    return bt, by


class Prefix:
    """Prefix sums of powers of t and cross terms with y (unit weights)."""

    def __init__(self, t, y):
        self.t = t
        self.y = y
        self.n = len(t)
        self.W = [0.0] * (self.n + 1)
        self.T = [0.0] * (self.n + 1)
        self.T2 = [0.0] * (self.n + 1)
        self.T3 = [0.0] * (self.n + 1)
        self.T4 = [0.0] * (self.n + 1)
        self.Y = [0.0] * (self.n + 1)
        self.TY = [0.0] * (self.n + 1)
        self.T2Y = [0.0] * (self.n + 1)
        self.Y2 = [0.0] * (self.n + 1)
        for i in range(self.n):
            ti = t[i]
            yi = y[i]
            self.W[i + 1] = self.W[i] + 1.0
            self.T[i + 1] = self.T[i] + ti
            self.T2[i + 1] = self.T2[i] + ti * ti
            self.T3[i + 1] = self.T3[i] + ti * ti * ti
            self.T4[i + 1] = self.T4[i] + ti * ti * ti * ti
            self.Y[i + 1] = self.Y[i] + yi
            self.TY[i + 1] = self.TY[i] + ti * yi
            self.T2Y[i + 1] = self.T2Y[i] + ti * ti * yi
            self.Y2[i + 1] = self.Y2[i] + yi * yi

    def seg(self, a, b):
        """(count, sum_y, sse around mean) for points [a, b)."""
        w = self.W[b] - self.W[a]
        if w <= 0:
            return 0.0, 0.0, 0.0
        sy = self.Y[b] - self.Y[a]
        sse = (self.Y2[b] - self.Y2[a]) - sy * sy / w
        return w, sy, max(sse, 0.0)

    def solve(self, rows, rhs):
        """Solve small linear system; return None if singular."""
        m = len(rhs)
        a = [list(rows[i]) + [rhs[i]] for i in range(m)]
        for c in range(m):
            piv = max(range(c, m), key=lambda r: abs(a[r][c]))
            if abs(a[piv][c]) < 1e-12:
                return None
            a[c], a[piv] = a[piv], a[c]
            for r in range(m):
                if r != c:
                    f = a[r][c] / a[c][c]
                    for k in range(c, m + 1):
                        a[r][k] -= f * a[c][k]
        return [a[i][m] / a[i][i] for i in range(m)]

    def fit_basis(self, sums):
        """sums: dict with S0,S1,S2,S3,S4,Sy,S1y,S2y,Syy for basis [1,h,h^2]."""
        rows = [
            [sums["S0"], sums["S1"], sums["S2"]],
            [sums["S1"], sums["S2"], sums["S3"]],
            [sums["S2"], sums["S3"], sums["S4"]],
        ]
        beta = self.solve(rows, [sums["Sy"], sums["S1y"], sums["S2y"]])
        if beta is None:
            return None, None
        sse = sums["Syy"] - sum(beta[i] * [sums["Sy"], sums["S1y"], sums["S2y"]][i] for i in range(3))
        return beta, max(sse, 0.0)

    def hinge_sums(self, tau, scale, quad):
        """Sums for h = max(0, t-tau)/scale over all points."""
        n = self.n
        k = bisect.bisect_right(self.t, tau)
        # sums over [k, n) of powers of (t-tau)
        w = self.W[n] - self.W[k]
        s1 = (self.T[n] - self.T[k]) - tau * w
        s2 = (self.T2[n] - self.T2[k]) - 2.0 * tau * (self.T[n] - self.T[k]) + tau * tau * w
        s3 = (
            (self.T3[n] - self.T3[k])
            - 3.0 * tau * (self.T2[n] - self.T2[k])
            + 3.0 * tau * tau * (self.T[n] - self.T[k])
            - tau * tau * tau * w
        )
        s4 = (
            (self.T4[n] - self.T4[k])
            - 4.0 * tau * (self.T3[n] - self.T3[k])
            + 6.0 * tau * tau * (self.T2[n] - self.T2[k])
            - 4.0 * tau * tau * tau * (self.T[n] - self.T[k])
            + tau * tau * tau * tau * w
        )
        sy1 = (self.TY[n] - self.TY[k]) - tau * (self.Y[n] - self.Y[k])
        sy2 = (
            (self.T2Y[n] - self.T2Y[k])
            - 2.0 * tau * (self.TY[n] - self.TY[k])
            + tau * tau * (self.Y[n] - self.Y[k])
        )
        sc = scale
        return {
            "S0": float(n),
            "S1": s1 / sc,
            "S2": s2 / (sc * sc),
            "S3": s3 / (sc * sc * sc) if quad else 0.0,
            "S4": s4 / (sc * sc * sc * sc) if quad else 0.0,
            "Sy": self.Y[n],
            "S1y": sy1 / sc,
            "S2y": sy2 / (sc * sc) if quad else 0.0,
            "Syy": self.Y2[n],
        }

    def kink_sums(self, tau, scale, quad):
        """Normal-equation sums for basis [1, u, h] or [1, u, h, h^2],
        u = min(t-tau,0)/scale, h = max(0,t-tau)/scale."""
        n = self.n
        k = bisect.bisect_right(self.t, tau)
        # pre segment [0,k): u = (t-tau)/scale
        wp = self.W[k]
        su = ((self.T[k]) - tau * wp) / scale
        suu = ((self.T2[k]) - 2.0 * tau * self.T[k] + tau * tau * wp) / (scale * scale)
        suy = ((self.TY[k]) - tau * self.Y[k]) / scale
        hs = self.hinge_sums(tau, scale, quad)
        sh = hs["S1"]
        shh = hs["S2"]
        shy = hs["S1y"]
        if not quad:
            rows = [
                [float(n), su, sh],
                [su, suu, 0.0],
                [sh, 0.0, shh],
            ]
            rhs = [self.Y[n], suy, shy]
        else:
            sh3 = hs["S3"]
            sh4 = hs["S4"]
            sh2y = hs["S2y"]
            rows = [
                [float(n), su, sh, shh],
                [su, suu, 0.0, 0.0],
                [sh, 0.0, shh, sh3],
                [shh, 0.0, sh3, sh4],
            ]
            rhs = [self.Y[n], suy, shy, sh2y]
        return rows, rhs, self.Y2[n]

    def ramp_sums(self, tau, length):
        """Sums for r = clip((t-tau)/length, 0, 1), basis [1, r]."""
        n = self.n
        k1 = bisect.bisect_right(self.t, tau)
        k2 = bisect.bisect_left(self.t, tau + length, k1)
        w_mid = self.W[k2] - self.W[k1]
        s1_mid = (self.T[k2] - self.T[k1]) - tau * w_mid
        s2_mid = (
            (self.T2[k2] - self.T2[k1])
            - 2.0 * tau * (self.T[k2] - self.T[k1])
            + tau * tau * w_mid
        )
        sy_mid = (self.TY[k2] - self.TY[k1]) - tau * (self.Y[k2] - self.Y[k1])
        w_hi = self.W[n] - self.W[k2]
        sr = s1_mid / length + w_hi
        srr = s2_mid / (length * length) + w_hi
        sry = sy_mid / length + (self.Y[n] - self.Y[k2])
        return {
            "S0": float(n),
            "S1": sr,
            "S2": srr,
            "S3": 0.0,
            "S4": 0.0,
            "Sy": self.Y[n],
            "S1y": sry,
            "S2y": 0.0,
            "Syy": self.Y2[n],
        }


def bic(sse, n, p):
    return n * math.log(max(sse, 1e-12) / n) + p * math.log(max(n, 2))


def detect_change(bt, by):
    """Fit candidate models on binned data; return best change dict or None."""
    B = len(bt)
    if B < 8:
        return None
    P = Prefix(bt, by)
    _, _, sse0 = P.seg(0, B)
    b0 = bic(sse0, B, 1)
    span = bt[-1] - bt[0]
    scale = span if span > 0 else 1.0
    cands = []

    # Step: two constant segments.
    best = None
    for k in range(2, B - 1):
        w1, s1, e1 = P.seg(0, k)
        w2, s2, e2 = P.seg(k, B)
        if w1 < 2 or w2 < 2:
            continue
        d = s2 / w2 - s1 / w1
        if best is None or e1 + e2 < best[0]:
            best = (e1 + e2, k, d, s1 / w1)
    if best and best[2] >= 0.15:
        cands.append({"kind": "step", "sse": best[0], "p": 3, "k": best[1],
                      "d": best[2], "base": best[3], "tau": bt[best[1]]})

    # Ramp step.
    lengths = sorted({max(1.0, span * f) for f in (0.02, 0.05, 0.1, 0.2, 0.35)})
    best = None
    for length in lengths:
        for k in range(1, B - 1):
            tau = bt[k]
            sums = P.ramp_sums(tau, length)
            rows = [[sums["S0"], sums["S1"]], [sums["S1"], sums["S2"]]]
            beta = P.solve(rows, [sums["Sy"], sums["S1y"]])
            if beta is None or beta[1] < 0.15:
                continue
            sse = sums["Syy"] - beta[0] * sums["Sy"] - beta[1] * sums["S1y"]
            if best is None or sse < best[0]:
                best = (max(sse, 0.0), k, beta[1], beta[0], length)
    if best:
        cands.append({"kind": "ramp", "sse": best[0], "p": 4, "k": best[1],
                      "d": best[2], "base": best[3], "tau": bt[best[1]],
                      "length": best[4]})

    # Kink: continuous piecewise linear, pre slope free, post slope steeper.
    for quad in (False, True):
        best = None
        for k in range(1, B - 1):
            tau = bt[k]
            rows, rhs, syy = P.kink_sums(tau, scale, quad)
            beta = P.solve(rows, rhs)
            if beta is None:
                continue
            h_end = (bt[-1] - tau) / scale
            if h_end <= 0:
                continue
            if quad:
                rise = beta[2] * h_end + beta[3] * h_end * h_end
                end_slope = beta[2] + 2.0 * beta[3] * h_end
                # post curve must be monotone non-decreasing
                if beta[2] < 0 or end_slope < 0:
                    continue
            else:
                rise = beta[2] * h_end
                end_slope = beta[2]
                if beta[2] <= 0:
                    continue
            if rise < 0.15:
                continue
            # slope must genuinely increase at the kink, and the pre
            # segment must not be a steep decline into a V shape
            if beta[2] < beta[1] + 0.25 * abs(beta[2]):
                continue
            if beta[1] < -0.3 * beta[2]:
                continue
            sse = syy - sum(beta[i] * rhs[i] for i in range(len(rhs)))
            avg_slope = rise / h_end
            cand = (max(sse, 0.0), k, rise, beta[0], end_slope, avg_slope)
            if best is None or cand[0] < best[0]:
                best = cand
        if best:
            cands.append({"kind": "hinge2" if quad else "hinge", "sse": best[0],
                          "p": 5 if quad else 4, "k": best[1], "d": best[2],
                          "base": best[3], "tau": bt[best[1]],
                          "end_slope": best[4], "avg_slope": best[5]})

    # Spike: three constant segments with recovery.
    best = None
    for k1 in range(2, B - 4):
        w1, s1, e1 = P.seg(0, k1)
        if w1 < 2:
            continue
        base = s1 / w1
        for k2 in range(k1 + 2, B - 1):
            w2, s2, e2 = P.seg(k1, k2)
            w3, s3, e3 = P.seg(k2, B)
            if w2 < 2 or w3 < 3:
                continue
            if bt[k2 - 1] - bt[k1] < 2.5 or bt[-1] - bt[k2] < 6.0:
                continue
            mid = s2 / w2
            post = s3 / w3
            d = mid - base
            if d < 0.2:
                continue
            if post > base + 0.45 * d or post < base - 0.25:
                continue
            sse = e1 + e2 + e3
            if best is None or sse < best[0]:
                best = (sse, k1, k2, d, base, post)
    if best:
        cands.append({"kind": "spike", "sse": best[0], "p": 5, "k": best[1],
                      "k2": best[2], "d": best[3], "base": best[4],
                      "post": best[5], "tau": bt[best[1]]})

    if not cands:
        return None
    for c in cands:
        c["bic"] = bic(c["sse"], B, c["p"])
    cands.sort(key=lambda c: c["bic"])
    top = cands[0]
    if top["bic"] >= b0 - 3.5:
        return None
    # Plateau override: a rise model can mimic a step whose plateau is
    # observable at the end. Decide step vs rise by the end behaviour.
    W = max(12.0, 0.15 * span)
    tail = [(bt[i], by[i]) for i in range(B) if bt[i] >= bt[-1] - W]
    end_rise = 0.0
    if len(tail) >= 4:
        mt = sum(x for x, _ in tail) / len(tail)
        my = sum(y for _, y in tail) / len(tail)
        var = sum((x - mt) ** 2 for x, _ in tail)
        slope = (
            sum((x - mt) * (y - my) for x, y in tail) / var if var > 0 else 0.0
        )
        end_rise = slope * W
    for c in cands:
        c["end_rise"] = end_rise
    step_c = next((c for c in cands if c["kind"] in ("step", "ramp")), None)
    kink_c = next((c for c in cands if c["kind"] in ("hinge", "hinge2")), None)
    if step_c is not None and kink_c is not None and abs(step_c["bic"] - kink_c["bic"]) <= 25.0:
        if top["kind"] in ("hinge", "hinge2"):
            if end_rise < 0.05 and step_c["tau"] <= bt[-1] - 0.8 * W:
                top = step_c
        elif top["kind"] in ("step", "ramp"):
            if end_rise > 0.1 and end_rise > 0.3 * step_c["d"]:
                top = kink_c
    top["bic_null"] = b0
    return top


def refine_onset(t, y, cand):
    """Refine onset on the raw clean series around the binned estimate."""
    n = len(t)
    tau0 = cand["tau"]
    # first raw index at/after tau0
    k0 = 0
    while k0 < n and t[k0] < tau0:
        k0 += 1
    lo = max(1, k0 - 20)
    hi = min(n - 1, k0 + 20)
    P = Prefix(t, y)
    kind = cand["kind"]
    if kind == "step":
        # Fit a ramp on the raw points; its start is the onset, for an
        # abrupt step as well as a finite ramp.
        span = t[-1] - t[0]
        lengths = sorted({0.5, 2.0, 4.0, 7.0, 12.0, 20.0,
                          max(1.0, span * 0.05), max(1.0, span * 0.12)})
        best = None
        for length in lengths:
            for k in range(lo, hi + 1):
                tau = (t[k - 1] + t[k]) / 2.0
                sums = P.ramp_sums(tau, length)
                beta = P.solve(
                    [[sums["S0"], sums["S1"]], [sums["S1"], sums["S2"]]],
                    [sums["Sy"], sums["S1y"]],
                )
                if beta is None or beta[1] < 0.1:
                    continue
                sse = sums["Syy"] - beta[0] * sums["Sy"] - beta[1] * sums["S1y"]
                if best is None or sse < best[0]:
                    best = (sse, tau, k)
        if best is None:
            return tau0, k0
        return best[1], best[2]
    if kind == "spike":
        best = None
        step = max(1, n // 200)
        for k1 in range(lo, hi + 1):
            w1, s1, e1 = P.seg(0, k1)
            if w1 < 2:
                continue
            base = s1 / w1
            k2s = list(range(k1 + 1, n, step))
            if k2s and k2s[-1] != n - 1:
                k2s.append(n - 1)
            for k2 in k2s:
                w2, s2, e2 = P.seg(k1, k2)
                w3, s3, e3 = P.seg(k2, n)
                if w2 < 1 or w3 < 1:
                    continue
                if s2 / w2 - base < 0.2:
                    continue
                sse = e1 + e2 + e3
                if best is None or sse < best[0]:
                    best = (sse, k1)
        if best is None:
            return tau0, k0
        k = best[1]
        return (t[k - 1] + t[k]) / 2.0, k
    if kind == "ramp":
        length = cand["length"]
        best = None
        cands_tau = [tau0]
        for k in range(lo, hi + 1):
            cands_tau.append((t[k - 1] + t[k]) / 2.0)
        for tau in cands_tau:
            sums = P.ramp_sums(tau, length)
            rows = [[sums["S0"], sums["S1"]], [sums["S1"], sums["S2"]]]
            beta = P.solve(rows, [sums["Sy"], sums["S1y"]])
            if beta is None or beta[1] < 0.1:
                continue
            sse = sums["Syy"] - beta[0] * sums["Sy"] - beta[1] * sums["S1y"]
            if best is None or sse < best[0]:
                best = (sse, tau)
        tau = best[1] if best else tau0
        k = 0
        while k < n and t[k] <= tau:
            k += 1
        return tau, max(k, 1)
    # hinge / hinge2: scan tau over midpoints near k0
    quad = kind == "hinge2"
    scale = t[-1] - t[0] if t[-1] > t[0] else 1.0
    best = None
    cands_tau = [tau0]
    for k in range(lo, hi + 1):
        cands_tau.append((t[k - 1] + t[k]) / 2.0)
    for tau in cands_tau:
        rows, rhs, syy = P.kink_sums(tau, scale, quad)
        beta = P.solve(rows, rhs)
        if beta is None:
            continue
        h_end = (t[-1] - tau) / scale
        if quad:
            if beta[2] < 0 or beta[2] + 2.0 * beta[3] * h_end < 0:
                continue
        elif beta[2] <= 0:
            continue
        sse = syy - sum(beta[i] * rhs[i] for i in range(len(rhs)))
        if best is None or sse < best[0]:
            best = (sse, tau)
    tau = best[1] if best else tau0
    k = 0
    while k < n and t[k] <= tau:
        k += 1
    return tau, max(k, 1)


def label_of(cand, t_end):
    kind = cand["kind"]
    if kind == "spike":
        return "spike_recovery"
    if kind == "step":
        return "step_stable"
    if kind == "ramp":
        if cand["tau"] + cand["length"] <= t_end - 0.02 * max(t_end, 1.0):
            return "step_stable"
        return "sustained_rise"
    if kind == "hinge":
        return "sustained_rise"
    # hinge2: plateaued at the end counts as a step
    if cand.get("end_rise", 1.0) < 0.05:
        return "step_stable"
    return "sustained_rise"


def confirmation(Ta, first_post_t):
    pre = [x for x in Ta if x < first_post_t]
    post = [x for x in Ta if x >= first_post_t]
    pre_span = (pre[-1] - pre[0]) if len(pre) >= 2 else 0.0
    post_span = (post[-1] - post[0]) if len(post) >= 2 else 0.0
    ok = len(pre) >= 6 and pre_span >= 10.0 and len(post) >= 7 and post_span >= 14.0
    return ok, len(pre), pre_span, len(post), post_span


def earlier_confirmed(t, y, Ta):
    """Detect a confirmed change inside a prefix series; return (label, onset)."""
    if len(t) < 15:
        return None
    bt, by = make_bins(t, y)
    cand = detect_change(bt, by)
    if cand is None:
        return None
    onset, k = refine_onset(t, y, cand)
    if k >= len(t):
        return None
    ok, _, _, _, _ = confirmation(Ta, t[k])
    if not ok:
        return None
    return label_of(cand, t[-1]), onset


def rule_c(t, y, Ta, sigma):
    """Check rule C tail departure. Return 'insufficient', a (label,onset)
    for an earlier confirmed change, or None."""
    n = len(t)
    thresh = max(0.22, 4.0 * sigma)
    clear = max(0.3, 5.0 * sigma)
    for j in range(n - 2, max(0, n - 14) - 1, -1):
        pre_t = [t[i] for i in range(j) if t[i] >= t[j] - 45.0]
        pre_y = [y[i] for i in range(j) if t[i] >= t[j] - 45.0]
        if len(pre_y) < 5:
            pre_y = y[:j]
            pre_t = t[:j]
        if len(pre_y) < 5:
            continue
        base = median(pre_y)
        elev = [i for i in range(j, n) if y[i] > base + thresh]
        if not (2 <= len(elev) <= 5):
            continue
        first_elev = elev[0]
        # departure only at the very end: nothing non-elevated after it
        if any(y[i] <= base + thresh for i in range(first_elev, n)):
            continue
        elev_med = median([y[i] for i in elev])
        if elev_med - base < clear:
            continue
        pre_active = [x for x in Ta if x < t[first_elev]]
        if not pre_active:
            continue
        midpoint = (pre_active[-1] + t[first_elev]) / 2.0
        if Ta[-1] - midpoint >= 7.0:
            continue
        # Exceptions: earlier confirmed change wins.
        earlier = earlier_confirmed(t[:first_elev], y[:first_elev],
                                     [x for x in Ta if x < t[first_elev]])
        if earlier is not None:
            return earlier
        # Return to an earlier high regime does not trigger C.
        regime = False
        bt, by = make_bins(t[:first_elev], y[:first_elev])
        for a in range(len(bt)):
            win = [by[i] for i in range(a, len(bt)) if bt[i] <= bt[a] + 21.0]
            win_t = [bt[i] for i in range(a, len(bt)) if bt[i] <= bt[a] + 21.0]
            if len(win) >= 5 and win_t[-1] - win_t[0] >= 7.0:
                if median(win) >= elev_med - 0.12:
                    regime = True
                    break
        if regime:
            return None
        # Restart transient: gap before departure, tail decaying.
        gap = t[first_elev] - t[first_elev - 1] if first_elev > 0 else 0.0
        if gap >= 5.0 and y[elev[-1]] < y[elev[0]] - 0.18:
            return None
        return "insufficient"
    return None


def classify(t, v):
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    active = split_active(t, v)
    Ta = [t[i] for i in active]
    ya = [math.log(v[i]) for i in active]
    # Rules A and B take precedence regardless of shape.
    if len(Ta) < 15:
        return "insufficient_data", None
    if Ta[-1] - Ta[0] < 14.0:
        return "insufficient_data", None
    gl = find_glitches(ya)
    tc = [Ta[i] for i in range(len(Ta)) if not gl[i]]
    yc = [ya[i] for i in range(len(Ta)) if not gl[i]]
    if len(tc) < 8:
        return "insufficient_data", None
    diffs = [abs(yc[i] - yc[i - 1]) for i in range(1, len(yc))]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.05
    sigma = clamp(sigma, 0.03, 0.3)

    c = rule_c(tc, yc, Ta, sigma)
    if c == "insufficient":
        return "insufficient_data", None
    if isinstance(c, tuple):
        label, onset = c
        return label, clamp(onset, t[0], t[-1])

    bt, by = make_bins(tc, yc)
    cand = detect_change(bt, by)
    if cand is None:
        return "no_change", None
    onset, k = refine_onset(tc, yc, cand)
    if k >= len(tc):
        return "no_change", None
    ok, pre_n, pre_span, post_n, post_span = confirmation(Ta, tc[k])
    label = label_of(cand, tc[-1])
    if ok and label in ("step_stable", "sustained_rise"):
        # A return to an earlier high regime is not a new change.
        post_level = median(by[-5:]) if len(by) >= 5 else by[-1]
        pre_max = None
        for a in range(len(bt)):
            if bt[a] >= tc[k]:
                break
            win = [by[i] for i in range(a, len(bt)) if bt[i] <= bt[a] + 21.0 and bt[i] < tc[k]]
            win_t = [bt[i] for i in range(a, len(bt)) if bt[i] <= bt[a] + 21.0 and bt[i] < tc[k]]
            if len(win) >= 5 and win_t[-1] - win_t[0] >= 7.0:
                m = median(win)
                if pre_max is None or m > pre_max:
                    pre_max = m
        if pre_max is not None and pre_max >= post_level - 0.1:
            earlier = earlier_confirmed(tc[:k], yc[:k], [x for x in Ta if x < tc[k]])
            if earlier is not None:
                return earlier[0], clamp(earlier[1], t[0], t[-1])
            return "no_change", None
    if ok:
        return label, clamp(onset, t[0], t[-1])
    # Not confirmed: a strong change with a solid post group still counts
    # when only the pre group is thin; anything else is not a change.
    if post_n >= 7 and post_span >= 14.0 and cand["d"] >= 0.4:
        return label, clamp(onset, t[0], t[-1])
    return "no_change", None


def run_case(data):
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is not None:
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.umask(0o022)
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            result = run_case(data)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
