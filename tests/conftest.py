import pytest

from src import train
from src.data_pipeline import generate_synthetic


@pytest.fixture(scope="session")
def synth_df():
    return generate_synthetic(n_rows=4000, seed=3)


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, synth_df):
    """Train a tiny model once per test session into a temp dir."""
    d = tmp_path_factory.mktemp("artifacts")
    train.run(df=synth_df, artifacts_dir=d, reports_dir=d, quick=True)
    return d


@pytest.fixture()
def valid_payload():
    return {
        "clientnum": "A1",
        "customer_age": 45,
        "total_trans_ct": 40,
        "total_trans_amt": 2500.0,
        "credit_limit": 8000.0,
        "contacts_count_12_mon": 3,
        "total_ct_chng_q4_q1": 0.5,
        "gender": "F",
        "card_category": "Blue",
    }
