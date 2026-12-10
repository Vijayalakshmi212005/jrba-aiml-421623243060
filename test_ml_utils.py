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
def test_encode_labels():
    assert ml_utils.encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_threshold_below():
    assert ml_utils.apply_threshold([0.2]) == [0]


def test_threshold_above():
    assert ml_utils.apply_threshold([0.8]) == [1]


def test_confusion_counts():
    assert ml_utils.confusion_counts([1, 0, 1, 0], [1, 1, 0, 0]) == (1, 1, 1, 1)


def test_precision_recall():
    assert ml_utils.precision_recall([1, 1, 0, 0], [1, 0, 1, 0]) == (0.5, 0.5)


def test_precision_recall_zero():
    assert ml_utils.precision_recall([0, 0], [0, 0]) == (0.0, 0.0)


def test_f1_normal():
    assert ml_utils.f1(0.5, 0.5) == 0.5


def test_f1_zero():
    assert ml_utils.f1(0.0, 0.0) == 0.0


def test_split_and_scale_shapes():
    X = [[1, 10], [2, 20], [3, 30], [4, 40],
         [5, 50], [6, 60], [7, 70], [8, 80]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]

    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)

    assert len(X_train) == 6
    assert len(X_test) == 2
    assert len(y_train) == 6
    assert len(y_test) == 2


def test_split_and_scale_reproducible():
    X = [[1], [2], [3], [4], [5], [6], [7], [8]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]

    first = ml_utils.split_and_scale(X, y)
    second = ml_utils.split_and_scale(X, y)

    assert first[0].tolist() == second[0].tolist()
    assert first[1].tolist() == second[1].tolist()
