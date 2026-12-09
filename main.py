"""Exact 0/1 knapsack solver (batch, file in / file out).

Per case, after dropping unusable items, pick the cheapest exact method:
  * everything fits              -> total value
  * n <= 34                      -> meet in the middle
  * n * W <= 3,000,000           -> DP over capacities
  * n * total value <= 3,000,000 -> DP over values
  * otherwise                    -> Pareto frontier of non-dominated pairs
When several methods apply, the one with the lowest estimated cost wins.
Only the Python standard library is used.
"""

import os
from bisect import bisect_right

LIMIT = 3_000_000


def enum_subsets(items):
    """All (weight, value) subset sums of items, as two parallel lists."""
    ws = [0]
    vs = [0]
    for w, v in items:
        ws += [x + w for x in ws]
        vs += [x + v for x in vs]
    return ws, vs


def prune_subsets(ws, vs, W):
    """Sort subset sums by weight and keep only non-dominated points:
    a point survives only if its value strictly exceeds every lighter
    point's value (among equal weights the (weight, value) sort puts the
    best value last, and only it can survive). A dominated subset can
    never be the better half of an optimal pair, so dropping it is safe."""
    # Pack each pair into one integer (value < M, so the integer order is
    # the (weight, value) lexicographic order) and sort plain ints, which
    # is faster than sorting tuples.
    M = max(vs) + 1
    keys = sorted([w * M + v for w, v in zip(ws, vs)])
    pw = []
    pv = []
    best = -1
    for k in keys:
        w, v = divmod(k, M)
        if w > W:
            break
        if v > best:
            best = v
            pw.append(w)
            pv.append(v)
    return pw, pv


def frontier_subsets(items, W, cap=1536):
    """Non-dominated subset sums of items, built incrementally: the
    frontier stays tiny when weights/values are unstructured, so this
    avoids enumerating all 2^(n/2) subsets. Returns None if the frontier
    grows past cap (near-collinear weights/values), where the caller
    falls back to full enumeration."""
    pw = [0]
    pv = [0]
    for w, v in items:
        cw = []
        cv = []
        for x, y in zip(pw, pv):
            nw = x + w
            if nw <= W:
                cw.append(nw)
                cv.append(y + v)
        nw_ = []
        nv_ = []
        i = j = 0
        best = -1
        lp, lc = len(pw), len(cw)
        while i < lp or j < lc:
            if j >= lc or (i < lp and pw[i] <= cw[j]):
                x, y = pw[i], pv[i]
                i += 1
            else:
                x, y = cw[j], cv[j]
                j += 1
            if y > best:
                best = y
                nw_.append(x)
                nv_.append(y)
        if len(nw_) > cap:
            return None
        pw, pv = nw_, nv_
    return pw, pv


def half_subsets(items, W):
    got = frontier_subsets(items, W)
    if got is not None:
        return got
    ws, vs = enum_subsets(items)
    return prune_subsets(ws, vs, W)


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    aw, av = half_subsets(items[:half], W)
    bw, bv = half_subsets(items[half:], W)
    ans = 0
    br = bisect_right
    for w, v in zip(aw, av):
        # bisect_right: a partner filling the knapsack exactly (== W) counts.
        i = br(bw, W - w) - 1
        if i >= 0:
            cand = v + bv[i]
            if cand > ans:
                ans = cand
    return ans


def solve_cap(items, W):
    # At most W // w items of weight w can ever be taken, so per distinct
    # weight only the highest-value ones can matter. This collapses the
    # many-item / tiny-capacity cases (e.g. 20,000 items with W = 60).
    if len(items) > 500:
        groups = {}
        for w, v in items:
            g = groups.get(w)
            if g is None:
                groups[w] = [v]
            else:
                g.append(v)
        items = []
        for w, vals in groups.items():
            k = W // w
            if len(vals) > k:
                vals.sort(reverse=True)
                del vals[k:]
            items += [(w, v) for v in vals]
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c - w] + v) for c >= w, in place, descending.
        # (Benchmarked locally: this plain loop beats slice/list-comp and
        # map-based updates, which pay for two temporary lists per item.)
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def solve_val(items, W, total_v):
    max_w = max(w for w, _ in items)
    inf = W + max_w + 1  # any weight above W is equivalent to unreachable
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        # dp[c] = min(dp[c], dp[c - v] + w) for c >= v, in place, descending.
        for c in range(total_v, v - 1, -1):
            nw = dp[c - v] + w
            if nw < dp[c]:
                dp[c] = nw
    ans = total_v
    while dp[ans] > W:
        ans -= 1
    return ans


def solve_pareto(items, W):
    pw = [0]
    pv = [0]
    for w, v in items:
        # Candidate points from taking this item.
        cw = []
        cv = []
        for x, y in zip(pw, pv):
            nw = x + w
            if nw <= W:
                cw.append(nw)
                cv.append(y + v)
        # Merge the two sorted-by-weight lists, pruning dominated points
        # (a point is kept only if its value beats every lighter point).
        nw_ = []
        nv_ = []
        i = j = 0
        best = -1
        lp, lc = len(pw), len(cw)
        while i < lp or j < lc:
            if j >= lc or (i < lp and pw[i] <= cw[j]):
                x, y = pw[i], pv[i]
                i += 1
            else:
                x, y = cw[j], cv[j]
                j += 1
            if y > best:
                best = y
                nw_.append(x)
                nv_.append(y)
        pw, pv = nw_, nv_
    return pv[-1]


def solve_case(items, W):
    # Drop items that can never be used.
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable or W <= 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    # Pick the cheapest applicable exact method. Costs are rough operation
    # counts; subset enumeration/pairing costs more per element than a DP
    # cell update, so MITM is charged a larger constant per subset.
    best_cost = None
    method = 3  # Pareto fallback
    if n * W <= LIMIT:
        best_cost = n * W + 20 * n
        method = 0
    if n * total_v <= LIMIT:
        c = n * total_v + 20 * n
        if best_cost is None or c < best_cost:
            best_cost = c
            method = 1
    if n <= 34:
        c = (1 << ((n + 1) // 2)) * 24
        if best_cost is None or c < best_cost:
            best_cost = c
            method = 2
    if method == 0:
        return solve_cap(usable, W)
    if method == 1:
        return solve_val(usable, W, total_v)
    if method == 2:
        return solve_mitm(usable, W)
    return solve_pareto(usable, W)


def main():
    if os.path.isdir("/input"):
        in_dir, out_dir = "/input", "/output"
    else:
        in_dir, out_dir = "./input", "./output"
    name = None
    for f in os.listdir(in_dir):
        if f.endswith(".in"):
            name = f
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    t = nums[0]
    pos = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        ia = items.append
        for _ in range(n):
            ia((nums[pos], nums[pos + 1]))
            pos += 2
        append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
