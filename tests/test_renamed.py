"""
The names ADR 0003 retires stay accepted until 3.0.0 (decisions 3 and 4): ``temporalcv._renamed``.

- ``renamed_keywords`` takes an old keyword in place of its new name, with a ``FutureWarning`` at
  the caller's line, and refuses the two names together.
- ``RenamedField`` and ``RenamedAttribute`` keep an old attribute as a property that warns;
  ``renamed_fields`` keeps a result type's old field as that property and as a keyword of its
  constructor.
- ``result_to_dict`` writes a renamed field under both keys, and the constructor takes both back;
  ``dataclasses.replace`` takes the old name; ``renamed_state`` loads an old pickle.
- ``temporalcv._rng``: an int seed gives the stream it gave before; a ``RandomState`` warns where
  it worked and names the fix where it did not; a bool is refused.

The package's own sites are tested in ``test_naming_canon.py``.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import sys
import warnings
from typing import Any, ClassVar

import numpy as np
import pytest

from temporalcv._renamed import (
    RENAMED_ATTRIBUTE,
    RenamedAttribute,
    RenamedField,
    renamed_fields,
    renamed_keywords,
    renamed_state,
)
from temporalcv._rng import (
    check_seed,
    generator,
    next_stage_seed,
    refuse_random_state,
    seed_sequence,
    warn_random_state,
)
from temporalcv._serialization import result_to_dict


@renamed_keywords(h="horizon", random_state="rng")
def ahead(errors: list[float], *, horizon: int = 1, rng: int | None = None) -> tuple[Any, ...]:
    return tuple(errors), horizon, rng


class Model:
    @renamed_keywords(random_state="rng")
    def __init__(self, *, rng: int | None = None) -> None:
        self.rng = rng

    random_state = RenamedAttribute("random_state", "rng")


@renamed_fields(h="horizon")
@dataclasses.dataclass(frozen=True, slots=True)
class Result:
    SCHEMA_VERSION: ClassVar[str] = "1"
    statistic: float
    horizon: int


@renamed_fields(p_value="pvalue", vals="values")
@dataclasses.dataclass(frozen=True, slots=True)
class Probability:
    SCHEMA_VERSION: ClassVar[str] = "1"
    pvalue: float
    values: list[float]


def caught(call: Any) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        result = call()
    return result, found


# ---------------------------------------------------------------------------------------
# renamed_keywords
# ---------------------------------------------------------------------------------------


def test_an_old_keyword_warns_and_gives_the_call_with_the_new_one() -> None:
    result, found = caught(lambda: ahead([1.0], h=3))

    assert result == ahead([1.0], horizon=3)
    assert [w.category for w in found] == [FutureWarning]
    assert str(found[0].message) == (
        "ahead(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter is "
        "named horizon: pass horizon=..."
    )


def test_the_warning_names_the_line_of_the_call() -> None:
    line = sys._getframe().f_lineno + 1
    _, found = caught(lambda: ahead([1.0], h=3))

    assert (found[0].filename, found[0].lineno) == (__file__, line)


def test_an_old_seed_says_what_rng_accepts() -> None:
    _, found = caught(lambda: ahead([1.0], random_state=4))

    assert str(found[0].message) == (
        "ahead(random_state=...) is deprecated and will be removed in temporalcv 3.0.0. Use "
        "rng=..., which accepts the same integers and also a numpy.random.Generator."
    )


def test_each_old_keyword_of_a_call_warns() -> None:
    result, found = caught(lambda: ahead([1.0], h=2, random_state=4))

    assert result == ((1.0,), 2, 4)
    assert len(found) == 2


def test_the_new_keyword_does_not_warn() -> None:
    _, found = caught(lambda: ahead([1.0], horizon=2, rng=4))

    assert found == []


def test_both_names_of_one_parameter_raise() -> None:
    with pytest.raises(TypeError, match="ahead got h and horizon, two names of one parameter"):
        ahead([1.0], h=2, horizon=2)


def test_a_call_that_does_not_bind_raises_without_the_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError):
            ahead(h=2)  # type: ignore[call-arg]


def test_the_signature_names_the_new_parameters_only() -> None:
    assert list(inspect.signature(ahead).parameters) == ["errors", "horizon", "rng"]
    assert getattr(ahead, RENAMED_ATTRIBUTE) == {"h": "horizon", "random_state": "rng"}


def test_a_class_is_named_in_the_warning_of_its_init() -> None:
    model, found = caught(lambda: Model(random_state=3))

    assert model.rng == 3
    assert str(found[0].message).startswith("Model(random_state=...) is deprecated")


@pytest.mark.parametrize(
    ("renames", "error"),
    [
        ({"h": "nope"}, "takes no parameter nope by keyword"),
        ({"horizon": "horizon"}, "still has a parameter horizon"),
    ],
)
def test_a_rename_the_signature_does_not_allow_is_refused(
    renames: dict[str, str], error: str
) -> None:
    def function(*, horizon: int = 1) -> int:
        return horizon

    with pytest.raises(ValueError, match=error):
        renamed_keywords(**renames)(function)


def test_a_positional_only_parameter_cannot_be_renamed() -> None:
    def function(horizon: int, /) -> int:
        return horizon

    with pytest.raises(ValueError, match="takes no parameter horizon by keyword"):
        renamed_keywords(h="horizon")(function)


def test_the_decorator_goes_on_the_function_and_once() -> None:
    with pytest.raises(TypeError, match="below @classmethod"):
        renamed_keywords(h="horizon")(classmethod(lambda _cls, horizon=1: horizon))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="has its renamed keywords already"):
        renamed_keywords(seed="rng")(ahead)


# ---------------------------------------------------------------------------------------
# RenamedField, RenamedAttribute and the stored keys
# ---------------------------------------------------------------------------------------


def test_an_old_field_warns_and_reads_the_new_one() -> None:
    value, found = caught(lambda: Result(statistic=1.5, horizon=4).h)

    assert value == 4
    assert str(found[0].message) == (
        "Result.h is deprecated and will be removed in temporalcv 3.0.0. The field is named "
        "horizon: read horizon"
    )


def test_an_old_field_is_not_a_field() -> None:
    assert [f.name for f in dataclasses.fields(Result)] == ["statistic", "horizon"]
    assert isinstance(inspect.getattr_static(Result, "h"), RenamedField)
    assert list(inspect.signature(Result).parameters) == ["statistic", "horizon"]


def test_a_result_built_with_the_old_keyword_warns_and_equals_the_new() -> None:
    built, found = caught(lambda: Result(statistic=1.5, h=4))  # type: ignore[call-arg]

    assert built == Result(statistic=1.5, horizon=4) == Result(1.5, 4)
    assert [str(w.message) for w in found] == [
        "Result(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter "
        "is named horizon: pass horizon=..."
    ]
    with pytest.raises(TypeError, match="Result got h and horizon"):
        Result(statistic=1.5, h=4, horizon=5)  # type: ignore[call-arg]


def test_a_result_pickled_with_the_values_in_field_order_loads() -> None:
    loaded = object.__new__(Result)

    loaded.__setstate__([1.5, 4])  # type: ignore[attr-defined]

    assert loaded == Result(statistic=1.5, horizon=4)


@pytest.mark.parametrize(
    ("renames", "error", "kind"),
    [
        ({"h": "nope"}, "Result2 has no field nope", ValueError),
        ({"horizon": "statistic"}, "Result2 still has a field horizon", ValueError),
        ({"h": "horizon", "lag": "nope"}, "Result2 has no field nope", ValueError),
        ({"nope_method": "horizon"}, "Result2 has an attribute nope_method already", ValueError),
        ({"h": "horizon", "lag": "horizon"}, "maps two old names to horizon", ValueError),
    ],
)
def test_a_field_rename_the_class_does_not_allow_is_refused(
    renames: dict[str, str], error: str, kind: type[Exception]
) -> None:
    @dataclasses.dataclass(frozen=True, slots=True)
    class Result2:
        statistic: float
        horizon: int

        def nope_method(self) -> None:
            pass

    init = Result2.__init__

    with pytest.raises(kind, match=error):
        renamed_fields(**renames)(Result2)
    assert Result2.__init__ is init
    assert not [v for v in vars(Result2).values() if isinstance(v, RenamedField)]


def test_renamed_fields_goes_on_a_dataclass() -> None:
    class Plain:
        horizon = 1

    with pytest.raises(TypeError, match="Plain is no dataclass"):
        renamed_fields(h="horizon")(Plain)


@pytest.mark.parametrize("options", [{"frozen": True}, {"slots": True}, {}])
def test_renamed_fields_takes_a_frozen_dataclass_with_slots(options: dict[str, bool]) -> None:
    """Any other kind pickles by name, and a pickle of 2.5.0 would not load into the new field."""

    @dataclasses.dataclass(**options)
    class Loose:
        horizon: int

    with pytest.raises(
        TypeError, match="takes a frozen dataclass with slots, .*: Loose is not one"
    ):
        renamed_fields(h="horizon")(Loose)


def test_replace_takes_the_old_name_and_warns_at_the_line_that_called_it() -> None:
    original = Result(statistic=1.5, horizon=4)

    replaced, found = caught(lambda: dataclasses.replace(original, h=6))  # type: ignore[misc]
    kept, none_found = caught(lambda: dataclasses.replace(original, statistic=2.5))

    assert replaced == Result(statistic=1.5, horizon=6)
    assert [str(w.message) for w in found] == [
        "Result(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter "
        "is named horizon: pass horizon=..."
    ]
    assert found[0].filename == __file__
    assert kept == Result(statistic=2.5, horizon=4)
    assert none_found == []


def test_replace_with_both_names_and_two_values_raises() -> None:
    with pytest.raises(TypeError, match="Result got h and horizon, two names of one parameter"):
        dataclasses.replace(Result(statistic=1.5, horizon=4), h=6, horizon=7)  # type: ignore[misc]


@pytest.mark.skipif(sys.version_info < (3, 13), reason="copy.replace is new in Python 3.13")
def test_copy_replace_takes_the_old_name_and_warns_at_the_line_that_called_it() -> None:
    import copy

    replaced, found = caught(lambda: copy.replace(Result(statistic=1.5, horizon=4), h=6))  # type: ignore[attr-defined]

    assert replaced == Result(statistic=1.5, horizon=6)
    assert [w.filename for w in found] == [__file__]


def test_a_stored_result_builds_the_result_again_without_a_warning() -> None:
    original = Probability(pvalue=math.nan, values=[1.0, 2.0])
    payload = {k: v for k, v in result_to_dict(original).items() if k != "schema_version"}

    rebuilt, found = caught(lambda: Probability(**payload))

    assert math.isnan(rebuilt.pvalue) and rebuilt.values == [1.0, 2.0]
    assert found == []
    with pytest.raises(TypeError, match="Probability got p_value and pvalue"):
        Probability(**{**payload, "pvalue": 0.5})


def test_the_old_key_holds_a_copy_of_its_own() -> None:
    stored = result_to_dict(Probability(pvalue=0.2, values=[1.0, 2.0]))

    stored["values"].append(3.0)

    assert stored["vals"] == [1.0, 2.0]


def test_a_renamed_field_is_stored_under_both_keys_the_old_after_the_new() -> None:
    _, found = caught(lambda: result_to_dict(Result(statistic=1.5, horizon=4)))
    stored = result_to_dict(Result(statistic=1.5, horizon=4))

    assert list(stored.items()) == [
        ("schema_version", "1"),
        ("statistic", 1.5),
        ("horizon", 4),
        ("h", 4),
    ]
    assert found == []  # writing the old key reads no old field


def test_an_old_attribute_warns_and_reads_and_sets_the_new_one() -> None:
    model = Model(rng=1)

    value, found = caught(lambda: model.random_state)
    _, set_found = caught(lambda: setattr(model, "random_state", 9))

    assert value == 1
    assert model.rng == 9
    assert str(found[0].message) == (
        "Model.random_state is deprecated and will be removed in temporalcv 3.0.0. The "
        "attribute is named rng: use rng"
    )
    assert [w.category for w in set_found] == [FutureWarning]


def test_an_old_attribute_deletes_the_new_one() -> None:
    model = Model(rng=1)

    _, found = caught(lambda: delattr(model, "random_state"))

    assert not hasattr(model, "rng")
    assert [w.category for w in found] == [FutureWarning]


def test_a_read_that_fails_raises_without_the_warning() -> None:
    model = object.__new__(Model)  # no rng was ever set

    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        with pytest.raises(AttributeError, match="rng"):
            model.random_state  # noqa: B018

    assert found == []


@pytest.mark.parametrize("kind", [RenamedField, RenamedAttribute])
def test_a_name_renamed_to_itself_is_refused(kind: type[property]) -> None:
    with pytest.raises(ValueError, match="gives one name twice"):
        kind("horizon", "horizon")  # type: ignore[call-arg]


def test_two_old_names_of_one_parameter_are_refused() -> None:
    def function(*, rng: int | None = None) -> int | None:
        return rng

    with pytest.raises(ValueError, match="function maps two old names to rng"):
        renamed_keywords(seed="rng", random_state="rng")(function)


def test_a_state_pickled_before_the_rename_is_given_the_new_name() -> None:
    assert renamed_state({"random_state": 3, "n": 5}, random_state="rng") == {"n": 5, "rng": 3}
    assert renamed_state({"rng": 4}, random_state="rng") == {"rng": 4}
    assert renamed_state({"random_state": 3, "rng": 4}, random_state="rng") == {"rng": 4}


# ---------------------------------------------------------------------------------------
# The seed: temporalcv._rng
# ---------------------------------------------------------------------------------------

try:
    np.random.default_rng(np.random.RandomState(0))
    CONVERTS = True  # NumPy wraps the RandomState's bit generator
except TypeError:
    CONVERTS = False


def test_an_int_seed_gives_the_stream_default_rng_gives() -> None:
    assert generator(7).integers(1000, size=5).tolist() == (
        np.random.default_rng(7).integers(1000, size=5).tolist()
    )


def test_a_generator_is_used_as_it_is() -> None:
    stream = np.random.default_rng(3)

    assert generator(stream) is stream


@pytest.mark.skipif(not CONVERTS, reason="this NumPy refuses a RandomState in default_rng")
def test_a_random_state_warns_and_is_converted_as_numpy_converts_it() -> None:
    converted, found = caught(lambda: generator(np.random.RandomState(5)))
    expected = np.random.default_rng(np.random.RandomState(5))

    assert converted.integers(1000, size=5).tolist() == expected.integers(1000, size=5).tolist()
    assert [w.category for w in found] == [FutureWarning]
    assert str(found[0].message) == (
        "A numpy.random.RandomState seed is deprecated and will raise TypeError in temporalcv "
        "3.0.0: pass the int seed, or numpy.random.default_rng(seed)"
    )


@pytest.mark.skipif(CONVERTS, reason="this NumPy converts a RandomState in default_rng")
def test_a_random_state_numpy_refuses_raises_with_the_fix() -> None:
    with pytest.raises(
        TypeError, match=r"random_state takes None, an int .*numpy\.random\.default_rng\(seed\)"
    ):
        generator(np.random.RandomState(5), "random_state")


def test_a_random_state_is_refused_where_no_numpy_took_it() -> None:
    with pytest.raises(TypeError, match=r"rng takes None, an int or a numpy\.random\.Generator"):
        seed_sequence(np.random.RandomState(5))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pass the int seed"):
        refuse_random_state(np.random.RandomState(5))


def test_anything_but_a_random_state_passes_the_checks_without_a_word() -> None:
    for seed in (None, 3, np.random.default_rng(3)):
        _, found = caught(lambda seed=seed: (warn_random_state(seed), refuse_random_state(seed)))
        assert found == []


def test_an_int_seed_spawns_the_sequence_the_old_seed_spawned() -> None:
    assert seed_sequence(11).entropy == np.random.SeedSequence(11).entropy
    assert seed_sequence(np.int64(11)).entropy == 11


def test_a_sequence_of_ints_spawns_the_sequence_the_old_seed_spawned() -> None:
    """2.5.0 handed ``random_state`` to ``SeedSequence`` as it was."""
    expected = np.random.SeedSequence([1, 2]).generate_state(4).tolist()

    assert seed_sequence([1, 2]).generate_state(4).tolist() == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [True, False, np.True_])
def test_a_bool_seed_is_refused(seed: Any) -> None:
    for function in (generator, seed_sequence, check_seed):
        with pytest.raises(
            TypeError, match="rng takes None, an int or a numpy.random.Generator, not a bool"
        ):
            function(seed)


def test_a_seed_numpy_refuses_raises_numpy_error_under_the_parameter_name() -> None:
    with pytest.raises(ValueError, match=r"^seed: "):
        generator(-1, "seed")
    with pytest.raises(TypeError, match=r"^rng: "):
        generator(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"^rng: "):
        seed_sequence(-1)


def test_a_checked_seed_is_not_drawn_from() -> None:
    stream = np.random.default_rng(3)
    state = stream.bit_generator.state

    check_seed(stream)
    _, found = caught(lambda: check_seed(np.random.RandomState(1)))

    assert stream.bit_generator.state == state
    assert [w.category for w in found] == [FutureWarning]  # on every NumPy: nothing is converted
    with pytest.raises(TypeError, match="^rng: "):
        check_seed(1.5)


def test_an_int_seeds_the_next_stage_afresh_and_a_generator_continues() -> None:
    stream = np.random.default_rng(5)

    assert next_stage_seed(5, stream) == 5
    assert next_stage_seed(np.int64(5), stream) == 5
    assert next_stage_seed(None, stream) is None
    assert next_stage_seed(stream, stream) is stream
    assert next_stage_seed(np.random.RandomState(5), stream) is stream


def test_a_generator_supplies_the_entropy_of_the_sequence_and_advances() -> None:
    stream = np.random.default_rng(2)
    first = seed_sequence(stream).entropy
    second = seed_sequence(stream).entropy

    assert first != second
    assert seed_sequence(np.random.default_rng(2)).entropy == first
