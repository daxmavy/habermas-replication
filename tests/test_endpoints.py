"""The position-axis endpoints: generic phrase plus the released statement, with 'NOT' lowercased as in SM 5.1.2's example."""
from hm_fig4c.data import ENDPOINT_STYLES, endpoint_texts


def test_prefixed_endpoints_lowercase_the_released_not():
    aff, neg = endpoint_texts("The UK should raise taxes.", "The UK should NOT raise taxes.")
    assert aff == "Yes, I agree. The UK should raise taxes."
    assert neg == "No, I disagree. The UK should not raise taxes."


def test_there_is_one_prefixed_reading():
    assert "prefixed_not_lower" not in ENDPOINT_STYLES
