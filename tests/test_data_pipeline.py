import numpy as np
import pandas as pd

from src.data_pipeline import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    TARGET,
    build_preprocessor,
    load_bankchurners,
    prepare_frame,
    split_data,
)


def test_split_is_disjoint_and_stratified(synth_df):
    train, val, test, info = split_data(synth_df)
    ids = [set(d["clientnum"]) for d in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(synth_df)
    base = synth_df[TARGET].mean()
    for d in (train, val, test):
        assert abs(d[TARGET].mean() - base) < 0.01  # stratification keeps the 16% rate


def test_preprocessor_fitted_on_train_only(synth_df):
    train, val, _, _ = split_data(synth_df)
    pre = build_preprocessor().fit(prepare_frame(train))
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    i = NUMERIC.index("total_trans_ct")
    assert np.isclose(scaler.mean_[i], train["total_trans_ct"].mean())
    assert not np.isclose(scaler.mean_[i], synth_df["total_trans_ct"].mean(), atol=1e-9)


def test_unseen_category_and_missing_do_not_crash(synth_df):
    train, _, _, _ = split_data(synth_df)
    pre = build_preprocessor().fit(prepare_frame(train))
    row = train.head(2).copy()
    row.loc[row.index[0], "card_category"] = "Diamond"  # never seen in training
    row.loc[row.index[1], "credit_limit"] = np.nan
    row.loc[row.index[1], "gender"] = None
    Z = pre.transform(prepare_frame(row))
    assert np.isfinite(Z).all()


def test_loader_drops_leaky_naive_bayes_columns(tmp_path, synth_df):
    raw = synth_df.rename(columns={"clientnum": "CLIENTNUM"}).copy()
    raw["Attrition_Flag"] = np.where(raw[TARGET] == 1, "Attrited Customer", "Existing Customer")
    raw = raw.drop(columns=[TARGET])
    raw["Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1"] = 0.1
    raw["Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2"] = 0.9
    raw.columns = [c.title() if c in FEATURES else c for c in raw.columns]
    path = tmp_path / "BankChurners.csv"
    raw.to_csv(path, index=False)
    df = load_bankchurners(path)
    assert not [c for c in df.columns if c.startswith("naive")]
    assert set(df[TARGET].unique()) <= {0, 1}
    assert df[TARGET].sum() == synth_df[TARGET].sum()


def test_prepare_frame_handles_garbage_values():
    df = pd.DataFrame({"credit_limit": ["abc", "5000"], "gender": ["  F ", ""]})
    out = prepare_frame(df)
    assert np.isnan(out.loc[0, "credit_limit"]) and out.loc[1, "credit_limit"] == 5000
    assert out.loc[0, "gender"] == "F" and pd.isna(out.loc[1, "gender"])
    assert list(out.columns) == NUMERIC + CATEGORICAL
