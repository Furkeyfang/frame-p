from data.template_expr import make_expression, distractors_of


def test_single_instance():
    assert make_expression([("car", [0, 0, 10, 10])], 0, 100, 100) == "the car"


def test_extremes_and_ordinals_are_unique():
    inst = [("person", [0, 40, 10, 60]), ("person", [30, 40, 40, 60]), ("person", [60, 40, 70, 60]), ("person", [90, 40, 100, 60])]
    assert make_expression(inst, 0, 100, 100) == "the leftmost person"
    assert make_expression(inst, 3, 100, 100) == "the rightmost person"
    e1 = make_expression(inst, 1, 100, 100)
    assert e1 in ("the second person from the left", "the third person from the right")
    assert len(distractors_of(inst, 1)) == 3


def test_tie_is_rejected():
    inst = [("car", [0, 0, 10, 10]), ("car", [0.5, 0, 10.5, 10])]   # centres 1px apart -> no unique descriptor
    assert make_expression(inst, 0, 100, 100) is None


def test_other_class_does_not_interfere():
    inst = [("car", [0, 0, 10, 10]), ("bus", [50, 50, 90, 90])]
    assert make_expression(inst, 0, 100, 100) == "the car"
