import ml_utils
def test_addition():
    assert 2 + 3 == 5

def test_subtraction():
    assert 5 - 2 == 3

def test_multiplication():
    assert 3 * 4 == 12

def test_division():
    assert 10 / 2 == 5
def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]
