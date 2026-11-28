from ds_prep.internals.closures import make_counter, make_scorers


def test_make_scorers_independent_thresholds() -> None:
    scorers = make_scorers([0.3, 0.6])

    assert [scorer(0.5) for scorer in scorers] == [True, False]


def test_make_counter_increments() -> None:
    counter = make_counter()

    assert counter() == 1
    assert counter() == 2
    assert counter() == 3


def test_make_counter_independent_instances() -> None:
    counter1 = make_counter()
    counter2 = make_counter()

    assert counter1() == 1
    assert counter1() == 2
    assert counter2() == 1
