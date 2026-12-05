#!/usr/bin/env python3
"""Undervisited Radar — rank the Roblox games most likely to pass 100k visits
in the 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots, ground truth included):
  * per game, fit a log-linear trend to its nonzero daily visits -> slope and
    R^2. Smooth exponential growth (slope > 0, high R^2) is the strongest
    signal: a game whose daily visits grow smoothly keeps growing, while a
    noisy/jumpy rise is usually a one-day spike that fades.
  * required forward ratio r_req = ((100000 - visits) / 30) / recent level:
    how many times its current daily rate a game must sustain. Smooth growers
    with r_req <= 5 break out about half the time; r_req > 15 almost never.
  * last-day momentum (last day / 14-day peak): a game far below its peak
    is a fading one-day spike (0/563 broke out at last/max < 0.5), while a
    smooth grower is still at its peak.
  * staying power (favorites share, session length) and a new-launch prior
    (games with only a few days of history, judged by their early level).
  * a logistic regression over 19 such features gives P(breakout) per game.
  * week fingerprint: a week where nothing broke out has almost no smooth
    growers (<= 3 in the practice set, vs >= 10 in a quiet week), so with
    >= 100 eligible games and <= 3 smooth growers the answer is the empty
    list (the only way to score on a no-breakout week).
  * otherwise list the games with P above a week-type threshold,
    likeliest first, at most 10: P >= 0.20 in a hot week (many smooth
    growers, so many true breakouts) and P >= 0.30 in a quiet week
    (few true breakouts, so be selective). The smooth-grower count
    predicts the breakout count (14 growers -> 2 breakouts, 47 -> 16
    in the practice set).

Pure stdlib, no network, no randomness: the same input always yields the
same output bytes. Reads MAKEFUN_INPUT_DIR/<id>.in (default /input), writes
MAKEFUN_OUTPUT_DIR/<id>.out (default /output); argv[1]/argv[2] override the
paths for local testing.
"""
import json
import math
import os
import statistics
import sys

W = [0.19588135998798353, -0.021329940819722615, -0.2366709326353272, 0.7049267482582277, 0.35252511314804064, 0.26854717176918486, 0.12256311350662234, 0.212342662570013, -0.1887510841352466, -0.2260496084895147, 0.2073330182275256, -0.1240148375230624, 0.0481096296328198, 0.1180007971635433, -0.30771391453595404, 0.11501873859846322, 0.16237215098309077, 0.004889743425486445, 0.6815009781939738]
B = -4.678823332007986
MU = [2.034530249463502, 0.0159784152849828, 0.35275672041121664, 0.019922982949476312, 0.05246721000601697, 1.3898709677419354, 0.12731182795698925, 0.3212554308191123, 0.027526881720430108, 0.013763440860215054, 3.5005397248293715, 1.5516363086419542, 0.01978494623655914, 0.7599929992809369, 1.366281611233028, 0.1367741935483871, 0.004082242831585246, 0.05390812403122256, 0.668964195304233]
SD = [0.6575567762368004, 0.0741511413926225, 0.3362824688086654, 0.04395376565429026, 0.029846975926636682, 0.774813571720197, 0.3333219571013634, 0.8562114854276052, 0.16361281377204287, 0.11650754820576009, 0.5710929929093937, 0.6869423078513257, 0.13926055585662694, 0.8138038249482235, 0.5267140812255455, 0.3436088098620189, 0.022076093487187996, 0.19044110059075328, 0.2619986869115341]
FEATS = ['logL', 'slope', 'r2', 'smooth_growth', 'fav', 'sess', 'new', 'logL_new', 'spike_hi', 'spike_mid', 'vis', 'age', 'flat_latent', 'r2_x_logL', 'log_rreq', 'feas', 'sg_feas', 'r2_feas', 'last_max']


def loglin(nz):
    n = len(nz)
    if n < 3:
        return 0.0, 0.0
    xs = list(range(n))
    ys = [math.log(x + 1) for x in nz]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    sr = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return b, (1.0 - sr / ss if ss > 0 else 0.0)


def feats(g):
    d = g["daily_visits"]
    nz = [x for x in d if x > 0]
    n = len(nz)
    lnz = statistics.median(nz[-5:]) if n else 0
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    b, r2 = loglin(nz) if n >= 5 else (0.0, 0.0)
    spike = max(d[-3:]) / max(1, lnz) if lnz > 0 else 0
    rreq = ((100000 - g["visits"]) / 30.0) / max(1, lnz) if lnz > 0 else 99.0
    sg = max(0.0, b) * r2
    feas = 1.0 if rreq <= 5 else 0.0
    # Last-day momentum: last day / 14-day peak. A game whose last day is far
    # below its peak (< 0.5) never broke out in the practice set (0/563) --
    # a one-day spike that fades. Smooth growers are at/near their peak.
    last_max = nz[-1] / max(nz) if n >= 3 else 0.8
    return {
        "logL": math.log10(lnz + 1),
        "slope": max(-0.1, min(0.35, b)),
        "r2": r2,
        "smooth_growth": sg,
        "fav": fav,
        "sess": sess / 10.0,
        "new": 1.0 if n <= 4 else 0.0,
        "logL_new": math.log10(lnz + 1) if n <= 4 else 0.0,
        "spike_hi": 1.0 if spike >= 5 else 0.0,
        "spike_mid": 1.0 if 2.5 <= spike < 5 else 0.0,
        "vis": math.log10(g["visits"] + 1),
        "age": math.log10(g["days_since_release"]),
        "flat_latent": 1.0 if (n >= 10 and abs(b) <= 0.03 and fav >= 0.07
                               and sess >= 16 and lnz >= 100) else 0.0,
        "r2_x_logL": r2 * math.log10(lnz + 1),
        "log_rreq": math.log10(max(1.0, min(99.0, rreq))),
        "feas": feas,
        "sg_feas": sg * feas,
        "r2_feas": r2 * feas,
        "last_max": last_max,
    }


def proba(f):
    z = B
    for j, k in enumerate(FEATS):
        z += W[j] * (f[k] - MU[j]) / SD[j]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def predict(snap):
    games = snap["games"]
    elig = [g for g in games if g["visits"] < 25000]
    # Week fingerprint: a no-breakout week has almost no smooth growers.
    smooth = 0
    for g in elig:
        f = feats(g)
        if f["slope"] > 0.06 and f["r2"] > 0.7:
            smooth += 1
    if len(elig) >= 100 and smooth <= 3:
        return []
    scored = []
    for g in elig:
        p = proba(feats(g))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Week-type threshold (v3): a hot week has many true breakouts, so the
    # marginal pick is likelier a hit -- include more (P >= 0.20); a quiet
    # week has few, so be selective (P >= 0.30). Smooth-grower count is the
    # week-type signal (it already drives the fingerprint above).
    thresh = 0.20 if smooth >= 20 else 0.30
    k = sum(1 for p, _ in scored if p >= thresh)
    k = max(1, min(10, k))
    return [gid for _, gid in scored[:k]]


def run_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = predict(snap)
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main(argv):
    if len(argv) >= 3:
        run_one(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        stem = os.path.splitext(os.path.basename(argv[1]))[0]
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        run_one(argv[1], os.path.join(out_dir, stem + ".out"))
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        run_one(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
