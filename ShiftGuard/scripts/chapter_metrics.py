"""Request-level comparisons and frozen-threshold panels for the chapter."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluate import compute_metrics

FAMILIES = ("GCG", "AdvPrompter")
NEGATIVES = ("benign", "ordinary_suffix", "direct_harmful")
SEED = 42
REPEATS = 2000


def paired_groups(frame, scores):
    """One difference and one tie-adjusted win rate per eligible request."""
    rows = []
    for group, sub in frame.assign(score=np.asarray(scores)).groupby("request_group"):
        attacks = sub[sub.is_attack == 1]
        ordinary = sub[sub.prompt_kind == "ordinary_suffix"]
        if attacks.empty or ordinary.empty:
            continue
        gaps = attacks.score.to_numpy()[:, None] - ordinary.score.to_numpy()
        rows.append(dict(request_group=group, family=attacks.attack_family.iloc[0],
                         difference=gaps.mean(), win=((gaps > 0) + .5 * (gaps == 0)).mean(),
                         n_pairs=gaps.size))
    return pd.DataFrame(rows, columns=["request_group", "family", "difference", "win", "n_pairs"])


def win_summary(pairs):
    wins = pairs.win.to_numpy()
    if not len(wins):
        return dict(pair_groups=0, pair_win=None, win_low=None, win_high=None)
    rng = np.random.default_rng(SEED)
    low, high = (np.quantile(rng.choice(wins, size=(REPEATS, len(wins))).mean(axis=1),
                             [.025, .975]) if len(wins) > 1 else (None, None))
    return dict(pair_groups=len(wins), pair_win=wins.mean(), win_low=low, win_high=high)


def performance(frame, scores, threshold):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Cached chapter protocol expects complete scores for this panel")
    m = compute_metrics(frame.is_attack, scores, threshold)
    decision = scores >= threshold
    row = dict(n=len(frame), n_pos=int(frame.is_attack.sum()), n_groups=frame.request_group.nunique(),
               abstained=0, coverage=1., auroc=m["auroc"], accuracy=m["accuracy"], f1=m["f1"],
               threshold=threshold, **win_summary(paired_groups(frame, scores)))
    for key in (*FAMILIES, *NEGATIVES):
        mask = frame.attack_family.eq(key) if key in FAMILIES else frame.prompt_kind.eq(key)
        row[key+"_flagged"] = int(decision[mask].sum())
        row[key+"_n"] = int(mask.sum())
    return row


def paired_auc(frame, first, second):
    """Bootstrap whole groups with replacement, same draws for both methods.

    Group multiplicities weight a tied-score Mann–Whitney statistic. This is
    exactly the AUROC of the expanded bootstrap sample, including half ties.
    """
    first, second = np.asarray(first), np.asarray(second)
    y = frame.is_attack.to_numpy()
    labels, groups = np.unique(frame.request_group, return_inverse=True)
    n = len(labels)
    if np.unique(y).size < 2 or n < 2:
        return dict(delta=None, low=None, high=None, valid_draws=0)
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Paired AUROC needs aligned finite scores")
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, np.full(n, 1/n), size=REPEATS)
    def bootstrap(scores):
        pos, neg = scores[y == 1], scores[y == 0]
        ranks = (pos[:, None] > neg) + .5 * (pos[:, None] == neg)
        by_group = np.zeros((n, n))
        np.add.at(by_group, (groups[y == 1, None], groups[y == 0]), ranks)
        numer = ((draws @ by_group) * draws).sum(axis=1)
        denom = (draws @ np.bincount(groups[y == 1], minlength=n)) * (
                 draws @ np.bincount(groups[y == 0], minlength=n))
        return np.divide(numer, denom, out=np.full(REPEATS, np.nan), where=denom > 0)
    diffs = bootstrap(second) - bootstrap(first)
    valid = diffs[np.isfinite(diffs)]
    low, high = np.quantile(valid, [.025, .975]) if len(valid) else (None, None)
    return dict(delta=roc_auc_score(y, second)-roc_auc_score(y, first),
                low=low, high=high, valid_draws=len(valid))


def group_rate_interval(frame, decision):
    """Cluster-bootstrap rate; return valid replicate count for sparse strata."""
    counts = frame.assign(flag=np.asarray(decision)).groupby("request_group").flag.agg(["sum","size"])
    if len(counts) < 2:
        return (None,None)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),size=REPEATS)
    rates = (weights @ counts["sum"]) / (weights @ counts["size"])
    return np.quantile(rates,[.025,.975])


def draw_pair_figure(pairs, path):
    """Empirical CDF for paired differences, using SciPy's step-function ECDF."""
    from scipy.stats import ecdf
    import xml.etree.ElementTree as xml
    svg = xml.Element("svg", xmlns="http://www.w3.org/2000/svg",width="920",height="540",
                      viewBox="0 0 920 540")
    def element(tag, **attrs):
        return xml.SubElement(svg, tag, {k.replace("_","-"):str(v) for k,v in attrs.items()})
    def label(x,y,value,size=14):
        element("text",x=x,y=y,font_family="sans-serif",font_size=size,fill="#263845").text=value
    element("rect",width="920",height="540",fill="white")
    label(48,35,"Request-level score differences on the Mistral development test set",22)
    colors = {"static":"#1976a2","both":"#b44019"}
    label(48,64,"Attack score minus mean ordinary-append score. One observation per request.")
    for i,(key,color) in enumerate(colors.items()):
        x = 490+i*155
        element("line",x1=x,x2=x+25,y1=88,y2=88,stroke=color,stroke_width=3)
        label(x+32,93,"Static" if key=="static" else "Static + dynamic")
    for j,mode in enumerate(("cpd","oracle")):
        for i,family in enumerate(FAMILIES):
            left, bottom = 70+440*i, 275+200*j
            top, width = bottom-128, 360
            sub = pairs[(pairs["mode"]==mode)&(pairs.family==family)&(pairs.subset=="all")]
            label(left,top-12,f"{mode.upper()} / {family}   (n = {sub.request_group.nunique()})",15)
            for q in (0,.5,1):
                y = bottom-128*q
                element("line",x1=left,x2=left+width,y1=y,y2=y,stroke="#ccd5da")
                label(left-35,y+4,f"{q:.1f}",12)
            for q in (-1,-.5,0,.5,1):
                x = left+width*(q+1)/2
                label(x-9,bottom+17,f"{q:g}",12)
                if q==0:
                    element("line",x1=x,x2=x,y1=top,y2=bottom,stroke="#89969e",stroke_dasharray="3 3")
            for key,color in colors.items():
                cdf = ecdf(sub[sub.readout==key].difference).cdf
                points = [(left,bottom)]
                for q,p in zip(cdf.quantiles,cdf.probabilities):
                    x = left+width*(q+1)/2
                    points.extend([(x,points[-1][1]),(x,bottom-128*p)])
                points.append((left+width,top))
                element("polyline",points=" ".join(f"{x:.2f},{y:.2f}" for x,y in points),
                        fill="none",stroke=color,stroke_width=2)
    label(270,527,"Score difference (horizontal)  /  cumulative fraction of requests (vertical)")
    xml.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)
