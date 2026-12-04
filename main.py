"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.

Method: a small logistic model scores every eligible game (visits < 25,000)
by its probability of reaching 100,000 visits within 30 days. The model
was fitted on the 12 public practice snapshots. Its inputs are per-game
growth signals (a spike-robust recent level, a log-linear growth slope and
a reliability-shrunk copy of it, recent acceleration, favorite share,
session length, age) plus week-level signals (how the whole platform and
its established games drifted, how many games are growing, how fast the
fastest growers are). Single-day spikes are deflated before any of this:
a day more than 3x the median of the days before it is capped at 3x that
median, because a spike fades within days while steady growth compounds.

Decision rule: if the best probability is below 0.15, the week looks like
a no-breakout week and the answer is the empty list. Otherwise every game
with probability at least 0.20 is picked, likeliest first, at most 10.
The output is deterministic: no randomness, no clock, no network.

Pure standard library; runs in well under a second per snapshot.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (L2 = 5).
# Feature order:
#   0 log(level)  1 slope  2 slope*reliability  3 shrunk slope  4 accel
#   5 log(fav share)  6 log(session)  7 log(days since release)
#   8 log(platform drift)  9 is new launch (<=4 nonzero days)
#   10 log(visits still needed)  11 had a >3x single-day jump
#   12 log(established-game drift)  13 share of growing games
#   14 median slope of the 20 fastest growers
WEIGHTS = [
    1.3577983464421328, 0.009604026376522972, 0.5214872717897592,
    0.4121995499071934, 0.32604179091436675, 0.5579323421922695,
    0.3707028527285927, -0.3210394047596134, -0.03265803527167926,
    0.257116770794919, -0.2972349116114577, -0.8385252104112582,
    -0.009755255452534962, 0.2818624662745331, 0.5646099042863001,
]
BIAS = -6.13962147863792
MEANS = [
    4.617418852923679, 0.010842753620510476, 0.010081861990270814,
    0.00801966664491087, 0.1563398508866454, -3.1134478396372103,
    2.4598924767869943, 3.5727746340272803, 0.19832215418141538,
    0.12731182795698925, 11.446982157075968, 0.10365591397849462,
    0.07177653062880732, 0.0984946236559109, 0.13266803393487983,
]
SCALES = [
    1.526845192473658, 0.08550498433803053, 0.06139260125467973,
    0.055443735671800984, 0.7839271021114099, 0.5982040179508085,
    0.620091331437786, 1.5817431155028097, 0.16246994241826976,
    0.33332195610135823, 0.07147674885333805, 0.3048136569705744,
    0.14264006014711306, 0.05353735157583461, 0.045757598304040976,
]

PICK_CUT = 0.20      # a game needs at least this probability to be listed
EMPTY_TOP = 0.15     # below this best probability, the week looks empty
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def despike(daily):
    """Cap spike days, then return (recent level, log growth slope, max jump).

    A day more than 3x the median of the nonzero days before it is capped
    at 3x that median. The level is the median of the last three nonzero
    capped days; the slope is the log-linear fit over all nonzero capped
    days, indexed by their day position.
    """
    capped = []
    for i, value in enumerate(daily):
        prev = [x for x in daily[:i] if x > 0]
        if prev and value > 0:
            base = median(prev)
            if base > 0 and value > 3.0 * base:
                capped.append(3.0 * base)
                continue
        capped.append(float(value))
    nonzero = [v for v in capped if v > 0]
    level = median(nonzero[-3:]) if nonzero else 0.0
    xs = [i for i, v in enumerate(capped) if v > 0]
    ys = [math.log(v) for v in capped if v > 0]
    slope = 0.0
    if len(xs) >= 2:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = num / den
    jump = 1.0
    for i in range(1, len(daily)):
        if daily[i - 1] > 0 and daily[i] > 0:
            jump = max(jump, daily[i] / daily[i - 1])
    return level, slope, jump


def drift_of(games, ndays):
    """Ratio of mean daily visits in the second week to the first week."""
    first = 0.0
    second = 0.0
    for g in games:
        daily = g.get("daily_visits") or []
        for d in range(min(ndays, len(daily))):
            if d < ndays // 2:
                first += daily[d]
            else:
                second += daily[d]
    if first <= 0:
        return 1.0
    return (second / max(ndays - ndays // 2, 1)) / (first / max(ndays // 2, 1))


def game_signals(game, week):
    """Per-game features; returns (design vector, game id) or None."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    if visits >= ELIGIBLE_VISITS:
        return None
    level, slope, jump = despike(daily)
    nz = sum(1 for x in daily if x > 0)
    fav_share = game.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min", 0) or 0
    days = game.get("days_since_release", 1) or 1
    clipped = max(-0.2, min(0.4, slope))
    reliability = min(nz, 14) / 14.0
    shrunk = clipped * (nz - 1) / (nz + 2.0) if nz >= 2 else 0.0
    nonzero = [x for x in daily if x > 0]
    if len(nonzero) >= 4:
        accel = math.log(max(median(nonzero[-3:]), 1.0)
                         / max(median(nonzero[:3]), 1.0))
    else:
        accel = 0.0
    need = TARGET_VISITS - visits
    return [
        math.log(max(level, 1.0)),
        clipped,
        clipped * reliability,
        shrunk,
        accel,
        math.log(max(fav_share, 0.005)),
        math.log(max(sess, 1.0)),
        math.log(max(days, 1.0)),
        math.log(max(week["drift"], 0.5)),
        1.0 if nz <= 4 else 0.0,
        math.log(max(need, 1.0)),
        1.0 if jump > 3.0 else 0.0,
        math.log(max(week["drift_est"], 0.5)),
        week["frac_grow"],
        week["med_top"],
    ], str(game.get("id"))


def week_signals(games):
    """Week-level signals shared by every game in the snapshot."""
    ndays = 14
    for g in games:
        daily = g.get("daily_visits") or []
        if daily:
            ndays = len(daily)
            break
    eligible = [g for g in games if (g.get("visits", 0) < ELIGIBLE_VISITS)]
    established = [g for g in games if (g.get("visits", 0) >= ELIGIBLE_VISITS)]
    slopes = []
    growing = 0
    for g in eligible:
        daily = g.get("daily_visits") or []
        level, slope, _jump = despike(daily)
        slopes.append(slope)
        if slope > 0.08 and level > 200:
            growing += 1
    slopes.sort()
    top = slopes[-20:] if slopes else []
    return {
        "drift": drift_of(games, ndays),
        "drift_est": drift_of(established, ndays) if established else 1.0,
        "frac_grow": (growing / len(eligible)) if eligible else 0.0,
        "med_top": median(top) if top else 0.0,
    }


def breakout_probability(design):
    total = BIAS
    for w, x, mu, sd in zip(WEIGHTS, design, MEANS, SCALES):
        total += w * (x - mu) / sd
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total)) if total < 30 else 1.0
    if total < -30:
        return 0.0
    return math.exp(total) / (1.0 + math.exp(total))


def rank_games(snapshot):
    games = snapshot.get("games") or []
    week = week_signals(games)
    scored = []
    for game in games:
        out = game_signals(game, week)
        if out is None:
            continue
        design, gid = out
        scored.append((breakout_probability(design), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] < EMPTY_TOP:
        return []
    return [gid for p, gid in scored if p >= PICK_CUT][:MAX_PICKS]


def find_paths():
    """Locate the input snapshot and where the answer goes.

    The grader runs `python3 main.py` with no arguments: the case sits
    alone in /input as <id>.in and the answer goes to /output/<id>.out.
    For local runs, `python3 main.py <input> [<output>]` overrides that.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        src = sys.argv[1]
        dst = src[:-3] + ".out" if src.endswith(".in") else src + ".out"
        return src, dst
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in %s" % in_dir)
    case = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")


def main():
    in_path, out_path = find_paths()
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = rank_games(snapshot)
    except Exception:
        picks = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
