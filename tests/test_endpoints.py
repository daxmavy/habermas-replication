"""The position-axis endpoints: generic phrase plus the released statement, with 'NOT' lowercased as in SM 5.1.2's example."""
from hm_fig4c.data import ENDPOINT_STYLES, endpoint_texts


def test_prefixed_endpoints_lowercase_the_released_not():
    aff, neg = endpoint_texts("The UK should raise taxes.", "The UK should NOT raise taxes.")
    assert aff == "Yes, I agree. The UK should raise taxes."
    assert neg == "No, I disagree. The UK should not raise taxes."


def test_there_is_one_prefixed_reading():
    assert "prefixed_not_lower" not in ENDPOINT_STYLES


def test_affine_projection_lands_in_the_hull_and_can_leave_the_convex_hull():
    """A projected point is an affine mix of the opinions; its weights sum to 1 but may be negative."""
    import numpy as np
    from hm_fig4c.analysis import affine_projection

    hull = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(affine_projection(np.array([0.3, 5.0, -2.0]), hull), [0.3, 0.0, 0.0])
    assert np.allclose(affine_projection(np.array([1.7, 5.0, -2.0]), hull), [1.7, 0.0, 0.0]), "outside the segment"
