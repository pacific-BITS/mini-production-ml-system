"""Interpretable heuristic baseline (also used as the serving fallback).

Rule: a card holder is flagged as likely to attrite when overall activity is
low (fewer than 55 transactions in the last 12 months) AND either the
transaction count dropped sharply Q4 vs Q1 (ratio < 0.6) or the customer
contacted the bank 4+ times in 12 months.
"""
import numpy as np
import pandas as pd


def heuristic_rule(df: pd.DataFrame) -> np.ndarray:
    """Return a 0/1 numpy array. Missing values are treated as 'no signal'."""
    trans_ct = pd.to_numeric(df["total_trans_ct"], errors="coerce")
    ct_chng = pd.to_numeric(df["total_ct_chng_q4_q1"], errors="coerce")
    contacts = pd.to_numeric(df["contacts_count_12_mon"], errors="coerce").fillna(0)
    flag = (trans_ct < 55) & ((ct_chng < 0.6) | (contacts >= 4))
    return flag.fillna(False).astype(int).to_numpy()
