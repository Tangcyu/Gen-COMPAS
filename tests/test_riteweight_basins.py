"""Committor basin labelling in RiteWeight."""
from tools.riteweight import determine_AB_functor


def test_shared_basin_size_is_unchanged():
    f = determine_AB_functor([0.0], [5.0], 1.0)
    assert [f([x]) for x in (0.5, 3.0, 4.5)] == ["A", "M", "B"]


def test_basin_b_can_have_its_own_box():
    f = determine_AB_functor([1.0, 0.25], [7.0, 3.75], [1.0, 0.25], [3.0, 0.75])
    assert f([1.5, 0.3]) == "A"
    assert f([1.5, 0.8]) == "M"
    assert f([9.5, 3.2]) == "B"
    assert f([9.5, 2.5]) == "M"
