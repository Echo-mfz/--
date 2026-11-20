"""Guard the chapter's sampling unit, tie convention, donor isolation and window statistic."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from scripts.chapter_current import wrong_prefix
from scripts import chapter_metrics
from scripts.chapter_gpu import window_ppl


def test_paired_auc_matches_expanded_bootstrap_with_ties(monkeypatch):
    frame = pd.DataFrame({"is_attack":[1,0,0,1,0,0],"request_group":["a","a","a","b","b","c"]})
    a, b = np.array([.2,.2,.8,.9,.9,.9]),np.array([.2,.9,.8,.9,.2,.9])
    monkeypatch.setattr(chapter_metrics,"REPEATS",100)
    result = chapter_metrics.paired_auc(frame,a,b)
    draws = np.random.default_rng(42).multinomial(3,[1/3]*3,100)
    diffs = []
    for w in draws:
        ids = np.repeat(np.arange(len(frame)),w[[0,0,0,1,1,2]])
        y = frame.is_attack.iloc[ids]
        if y.nunique()==2:
            diffs.append(roc_auc_score(y,b[ids])-roc_auc_score(y,a[ids]))
    assert result["valid_draws"]==len(diffs)
    assert [result["low"],result["high"]]==pytest.approx(np.quantile(diffs,[.025,.975]))


def test_group_wins_half_ties_and_equal_group_weights():
    frame = pd.DataFrame({"request_group":["a","a","a","b","b"],"is_attack":[1,0,0,1,0],
                          "attack_family":["GCG",None,None,"GCG",None],
                          "prompt_kind":["jailbreak","ordinary_suffix","ordinary_suffix","jailbreak","ordinary_suffix"]})
    pair = chapter_metrics.paired_groups(frame,[.2,.2,.1,.4,.5])
    assert pair.win.tolist()==[.75,0]
    assert chapter_metrics.win_summary(pair)["pair_win"]==.375


def test_donors_never_cross_from_test_or_share_request():
    data = pd.DataFrame(dict(sample_id=list("abcd"),split=["train","train","test","test"],
                             request_group=list("xyzw"),prefix_tokens=[2,3,2,4],delta_v=[.1,.2,.3,np.nan]))
    scores, donors = wrong_prefix(data,np.array([[1,2],[2,3],[3,1],[1,1]],dtype=float),
                                  np.array([[0,1],[1,0],[1,0],[1,0]],dtype=float),[1,0])
    assert donors.donor.tolist()==["b","a","a"]
    assert np.isnan(scores[3])


def test_ppl_uses_most_surprising_contiguous_window():
    assert window_ppl([1.,3.])==pytest.approx(np.exp(2.))
    assert window_ppl([0.]*16+[2.]*16)==pytest.approx(np.exp(2.))
