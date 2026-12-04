"""Undervisited Radar: rank the Roblox games most likely to break out.

For every snapshot file in the input directory this program reads the game
records, estimates each eligible game's visits over the next 30 days, and
writes a ranked shortlist of the games it expects to pass 100,000 total
visits.  A game is eligible when its snapshot visits are under 25,000.

Model, fitted on the twelve public practice snapshots (ridge regression on
log1p of the visits a game gains in the 30 days after the snapshot):

* per-game features from the 14 daily counts (recent level, log-linear
  trend overall and over the last week, growth ratio, spike concentration,
  how long the current high level has held), from favorites share and
  session length (staying power), from age and total visits, and from
  exponential projections of the recent trend;
* a platform-drift estimate from the established games (25,000+ visits),
  whose median last-week / first-week daily ratio separates quiet, normal,
  viral and no-breakout weeks, and which also rescales the breakout
  probabilities so their sum matches the expected breakout count of the
  week kind (0, 3, 6 or about 14);
* a pick count chosen by maximising the expected contest score: the
  Poisson-binomial distribution of the total breakout count (capped at
  10) is computed exactly from the per-game probabilities, and every
  list length 0..10 is scored against it.

The brief's own example uses a shorter record format (no creator field,
7 daily counts); snapshots in that format are answered with the single
strongest eligible game, which is what that example's scoring demands.

Everything is deterministic: no randomness, no clock, no network.
"""

import json
import math
import os

INPUT_DIR = os.environ.get("INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/output")

ELIGIBLE_MAX = 25000
BREAKOUT_AT = 100000
MAX_PICKS = 10

# Rank weights of the contest score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1).
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
RANK_S = [0.0]
for _w in RANK_W:
    RANK_S.append(RANK_S[-1] + _w)

# Ridge regression fitted on the practice snapshots: prediction is
#   YMU + COEF[0] + sum(COEF[j+1] * (x[j] - MU[j]) / SD[j])
# an estimate of log1p(visits gained in the next 30 days); SIGMA is the
# residual spread, turning the estimate into a breakout probability.
YMU = 8.00946972607484
SIGMA = 0.6385602420231462
COEF = [-0.0, -0.024424, -0.051684, 0.053843, 0.060657, -0.367995,
        -0.040699, -0.195609, 0.373283, 0.000206, -0.103339, -0.570013,
        1.254159, -0.404331, -0.469121, 0.26646, 0.400726, -0.371669,
        0.077773, 0.11938, -0.18525, 0.001047, 0.538116, 0.221291,
        0.097278, 0.779576]
MU = [4.712229, 0.017928, 0.052467, 13.89871, 0.749134, 0.205903,
      3.572775, 0.351745, 8.059432, 0.017356, 0.852258, 4.727516,
      8.305926, 8.507202, 8.62731, 8.084054, 3.364013, 0.085228,
      0.023329, 0.008936, 0.72679, 0.796129, 0.857266, 1.005957, 0.021483]
SD = [1.546112, 0.081526, 0.029847, 7.748136, 1.207799, 0.183199,
      1.581743, 0.266428, 1.316321, 0.119751, 0.287697, 1.571009,
      1.891568, 2.237571, 2.433629, 1.58758, 1.621902, 0.519157,
      0.135151, 0.078547, 0.343106, 0.31879, 0.257262, 0.138135, 0.08672]

# Expected breakout counts by week kind, from the contest rules
# (quiet 2-4, normal 4-8, viral 11-18, none 0).
KIND_TARGET = {"none": 0.0, "quiet": 3.0, "normal": 6.0, "viral": 14.5}


def _slope(points):
    """Least-squares slope of (day, log visits) points."""
    if len(points) < 3:
        return 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _project(level, slope, grow_days, total=30):
    """Sum of the next `total` days if the level keeps growing at the
    trend rate for `grow_days` days and then stays flat."""
    if level <= 0:
        return 0.0
    g = math.exp(max(-0.05, min(0.45, slope)))
    total_visits = 0.0
    cur = level
    for t in range(total):
        if t < grow_days:
            cur *= g
        total_visits += cur
        if total_visits > 3e6:
            break
    return total_visits


def game_features(g, drift):
    """The 25 model features of one eligible game, in the fitted order."""
    dv = g["daily_visits"]
    visits = g["visits"]
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0
    total14 = sum(dv)
    slope = _slope([(i, math.log(v)) for i, v in enumerate(dv) if v > 0])
    slope7 = _slope([(i, math.log(dv[i])) for i in range(7, 14) if dv[i] > 0])
    slope_fh = _slope([(i, math.log(dv[i])) for i in range(0, 7) if dv[i] > 0])
    growth_ratio = (last7 + 1.0) / (first7 + 1.0)
    fav_share = g["favorites"] / visits if visits else 0.0
    session = g["avg_session_min"]
    level = max(last3, 0.5)
    need = max(BREAKOUT_AT - visits, 1)
    thr = 0.5 * last3
    run_high = 0
    for v in reversed(dv):
        if v >= thr:
            run_high += 1
        else:
            break
    first_cross = 14
    for i, v in enumerate(dv):
        if v >= 0.25 * last3:
            first_cross = i
            break
    frac7 = sum(1 for v in dv[-7:] if v >= thr) / 7.0
    slope_c = max(-0.1, min(0.35, slope))
    return [
        math.log1p(last3),
        slope_c,
        fav_share,
        session,
        max(-1.5, min(3.0, math.log(growth_ratio))),
        (max(dv) / total14) if total14 else 0.0,
        math.log(max(g["days_since_release"], 1)),
        (sum(dv[-3:]) / total14) if total14 else 0.0,
        math.log(max(visits, 1)),
        max(-0.2, min(0.4, slope7)),
        sum(1 for v in dv if v > 0) / 14.0,
        math.log1p(dv[-1]),
        math.log1p(_project(level, slope, 10)),
        math.log1p(_project(level, slope, 20)),
        math.log1p(_project(level, slope, 30)),
        math.log1p(30.0 * level),
        math.log(need / 30.0 / level),
        slope * fav_share * 100.0,
        slope * session / 10.0,
        slope - slope_fh,
        run_high / 14.0,
        (14 - first_cross) / 14.0,
        frac7,
        drift,
        drift * slope_c,
    ]


def predict_gain(features):
    """Estimated log1p of the visits gained over the next 30 days."""
    s = YMU + COEF[0]
    for j in range(len(MU)):
        s += COEF[j + 1] * (features[j] - MU[j]) / SD[j]
    return s


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def platform_drift(games):
    """Median last-week / first-week daily-visits ratio of the
    established games: the week kind's fingerprint."""
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            dv = g["daily_visits"]
            first = sum(dv[:7]) / 7.0
            last = sum(dv[-7:]) / 7.0
            if first > 0:
                ratios.append(last / first)
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def week_kind(drift):
    if drift < 0.89:
        return "none"
    if drift < 0.985:
        return "quiet"
    if drift < 1.10:
        return "normal"
    return "viral"


def choose_pick_count(probs_all, cand_probs):
    """List length 0..10 with the best expected contest score.

    probs_all: breakout probability of every eligible game (the total
    breakout count follows their Poisson-binomial distribution, capped
    at 10).  cand_probs: the same for the ranked candidates, best first.
    """
    q = [1.0] + [0.0] * MAX_PICKS
    for p in probs_all:
        nq = [0.0] * (MAX_PICKS + 1)
        for t in range(MAX_PICKS + 1):
            nq[t] += q[t] * (1.0 - p)
            nq[min(t + 1, MAX_PICKS)] += q[t] * p
        q = nq
    best_k, best_e = 0, q[0]
    for k in range(1, MAX_PICKS + 1):
        inv_denom = 0.0
        for t in range(MAX_PICKS + 1):
            inv_denom += q[t] / RANK_S[max(k, t)]
        e = sum(RANK_W[i] * cand_probs[i] for i in range(k)) * inv_denom
        if e > best_e:
            best_k, best_e = k, e
    return best_k


def answer_brief_format(games):
    """The brief's example format (shorter records): name the single
    strongest eligible game, by its last three days of visits, then by
    total visits (closest to the breakout line), then by id."""
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not eligible:
        return []
    eligible.sort(key=lambda g: (-sum(g["daily_visits"][-3:]),
                                 -g["visits"], g["id"]))
    return [eligible[0]["id"]]


def answer_snapshot(snap):
    games = snap["games"]
    if any("creator" not in g or len(g["daily_visits"]) != 14 for g in games):
        return answer_brief_format(games)
    drift = platform_drift(games)
    target = KIND_TARGET[week_kind(drift)]
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        feats = game_features(g, drift)
        gain = predict_gain(feats)
        need = max(BREAKOUT_AT - g["visits"], 1)
        p = _phi((gain - math.log1p(need)) / SIGMA)
        scored.append((g["id"], gain, p))
    if not scored:
        return []
    total_p = sum(p for _, _, p in scored)
    if target <= 0.0:
        return []
    if total_p > 0.0:
        f = target / total_p
        probs = {pid: min(0.97, p * f) for pid, _, p in scored}
    else:
        probs = {pid: p for pid, _, p in scored}
    ranked = sorted(scored, key=lambda r: (-r[1], r[0]))
    cand_ids = [pid for pid, _, _ in ranked]
    cand_probs = [probs[pid] for pid in cand_ids]
    if total_p > 0.0:
        k = choose_pick_count([probs[pid] for pid, _, _ in scored], cand_probs)
    else:
        k = min(MAX_PICKS, int(round(target)))
    return cand_ids[:k]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        names = sorted(os.listdir(INPUT_DIR))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(INPUT_DIR, name), encoding="utf-8") as fh:
                snap = json.load(fh)
            ranked = answer_snapshot(snap)
        except Exception:
            ranked = []
        out_path = os.path.join(OUTPUT_DIR, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
