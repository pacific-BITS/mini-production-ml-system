import pytest
from pydantic import ValidationError

from src.serving.schemas import BatchRequest, CustomerFeatures


def test_valid_payload_accepted(valid_payload):
    assert CustomerFeatures(**valid_payload).clientnum == "A1"


@pytest.mark.parametrize(
    "patch",
    [
        {"customer_age": -3},
        {"total_trans_ct": -1},
        {"credit_limit": 10**9},  # absurd magnitude
        {"total_trans_amt": float("nan")},
        {"total_trans_ct": "many"},
        {"not_a_field": 1},  # extra="forbid"
    ],
)
def test_malformed_payloads_rejected(valid_payload, patch):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**valid_payload, **patch})


def test_missing_required_field_rejected(valid_payload):
    del valid_payload["total_trans_ct"]
    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_payload)


def test_unseen_category_is_accepted(valid_payload):
    assert CustomerFeatures(**{**valid_payload, "card_category": "Diamond"})


def test_batch_limits(valid_payload):
    with pytest.raises(ValidationError):
        BatchRequest(records=[])
    with pytest.raises(ValidationError):
        BatchRequest(records=[valid_payload] * 1001)
