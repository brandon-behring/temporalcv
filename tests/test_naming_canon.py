"""
ADR 0003, decision 4: one name per concept, applied to the package.

- No parameter of a public callable and no field of a public result type carries a spelling the
  canon retires, except at the sites ``KEPT`` names, each with its reason.
- Each rename of appendix C is in place. The callable takes the old keyword with a
  ``FutureWarning`` and returns what the new keyword returns, so an int seed gives the same
  numbers under both names (decision 3, item 7). The result type keeps its old field as a
  property that warns and as a keyword of its constructor that warns, and writes both keys. No
  other callable takes an old keyword.

The mechanism itself is tested in ``test_renamed.py``.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import inspect
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from temporalcv._renamed import RENAMED_ATTRIBUTE, RenamedField
from tests.test_keyword_only_api import (
    ADR,
    NEEDS,
    RAISES,
    _arguments,
    _call_target,
    _outcome,
    called_function,
    needs_adr,
    positional_slots,
    public_callables,
    resolve,
    same,
)

# The spellings the canon retires, each with its replacement (decision 4's table)
RETIRED = {
    "h": "horizon",
    "random_state": "rng",
    "seed": "rng",
    "block_size": "block_length",
    "max_lags": "max_lag",
    "nlags": "bandwidth",
    "significance": "alpha",
    "n_boot": "n_bootstrap",
    "p_value": "pvalue",
    "predicted": "predictions",
    "actual": "actuals",
    "initial_predictions": "predictions",
    "initial_actuals": "actuals",
    "errors1": "errors_1",
    "errors2": "errors_2",
}

_LEAVES = "it leaves in 3.0.0 (decision 6)"
_ONE_OUTCOME = "one outcome beside one prediction: singular, as prediction is"

# The public sites that keep a retired spelling, and why
KEPT = {
    ("temporalcv.cv.BlockedTimeSeriesCV", "block_size"): (
        "the size of a fold's block, another concept (decision 4, the three readings)"
    ),
    ("temporalcv.gates.gate_signal_verification", "block_size"): _LEAVES,
    ("temporalcv.gates.gate_signal_verification", "random_state"): _LEAVES,
    ("temporalcv.conformal.BootstrapUncertainty", "random_state"): (
        "no effect since 2.6.0; it leaves in 3.0.0 (decision 3, item 3; #129)"
    ),
    ("temporalcv.conformal.AdaptiveConformalPredictor.update", "actual"): _ONE_OUTCOME,
    ("temporalcv.conformal.BellmanConformalPredictor.update", "actual"): _ONE_OUTCOME,
}

PARAMETER_ROW = re.compile(
    r"^\| `(?P<old>\w+)` → `(?P<new>\w+)` \| (?P<count>\d+) \| (?P<callables>.+) \|$"
)
FIELD_ROW = re.compile(r"^\| `(?P<type>\w+)` \| `(?P<old>\w+)` → `(?P<new>\w+)` \|$")

# A value of each renamed parameter that is not its default, so that a dropped keyword shows
NEW_VALUES: dict[str, Any] = {
    "horizon": 2,
    "block_length": 5,
    "max_lag": 3,
    "bandwidth": 3,
    "alpha": 0.1,
    "n_bootstrap": 7,
    "rng": 7,
}


# ---------------------------------------------------------------------------------------
# Reading the package and appendix C
# ---------------------------------------------------------------------------------------


def retired_sites() -> dict[tuple[str, str], str]:
    """Each public parameter and result field with a retired spelling, and which it is."""
    found = {}
    for key, obj, _ in public_callables():
        try:
            parameters = list(inspect.signature(obj).parameters)
        except (TypeError, ValueError):
            parameters = []
        for name in parameters:
            if name in RETIRED:
                found[key, name] = "parameter"
        if inspect.isclass(obj) and dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                if field.name in RETIRED:
                    found[key, field.name] = "field"
    return found


@functools.cache
def appendix_c() -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """The parameter renames (callable, old, new) and the field renames (type, old, new)."""
    if not ADR.exists():
        return [], []
    text = ADR.read_text(encoding="utf-8")
    section = text[text.index("## Appendix C") :]
    head, fields_part = section.split("**Result fields", 1)
    parameters: list[tuple[str, str, str]] = []
    for line in head.splitlines():
        if not line.startswith("| `"):
            continue
        match = PARAMETER_ROW.match(line)
        if match is None:
            raise ValueError(f"a row of appendix C this test cannot read: {line}")
        names = re.findall(r"`([\w.]+)`", match["callables"])
        if len(names) != int(match["count"]):
            raise ValueError(f"the row counts {match['count']} callables and names {len(names)}")
        parameters += [(name, match["old"], match["new"]) for name in names]
    fields: list[tuple[str, str, str]] = []
    for line in fields_part.splitlines():
        if line.startswith("## "):
            break
        if not line.startswith("| `"):
            continue
        match = FIELD_ROW.match(line)
        if match is None:
            raise ValueError(f"a row of appendix C this test cannot read: {line}")
        fields.append((match["type"], match["old"], match["new"]))
    return parameters, fields


def public_class(name: str) -> type:
    found = {
        obj for _, obj, _ in public_callables() if inspect.isclass(obj) and obj.__name__ == name
    }
    if len(found) != 1:
        raise LookupError(f"{len(found)} public classes are named {name}")
    return found.pop()


def shown_name(obj: Any) -> str:
    """The name a warning gives a callable: a class's own, or the qualified name of a function."""
    return obj.__name__ if inspect.isclass(obj) else inspect.unwrap(obj).__qualname__


# ---------------------------------------------------------------------------------------
# The canon in the package
# ---------------------------------------------------------------------------------------


def test_no_public_name_carries_a_retired_spelling_but_the_kept_ones() -> None:
    found = retired_sites()

    assert {site: kind for site, kind in found.items() if site not in KEPT} == {}


def test_each_kept_spelling_is_still_a_public_site() -> None:
    """A site that changed leaves the list, so that the list says what is true."""
    assert set(KEPT) <= set(retired_sites())


def test_the_walk_reads_the_result_types_whose_fields_were_renamed() -> None:
    walked = {obj.__name__ for _, obj, _ in public_callables() if dataclasses.is_dataclass(obj)}

    assert {
        "CWTestResult",
        "DMTestResult",
        "EncompassingTestResult",
        "RealityCheckResult",
        "SPATestResult",
        "WildBootstrapResult",
    } <= walked


@needs_adr
def test_appendix_c_lists_44_parameters_and_6_fields() -> None:
    parameters, fields = appendix_c()

    assert (len(parameters), len(fields)) == (44, 6)


@needs_adr
def test_the_callables_that_take_an_old_keyword_are_those_of_appendix_c() -> None:
    """Its parameters, and the constructors of the result types whose fields it renames."""
    expected: dict[str, dict[str, str]] = defaultdict(dict)
    for name, old, new in appendix_c()[0]:
        expected[called_function(resolve(name)[1])][old] = new
    for type_name, old, new in appendix_c()[1]:
        expected[called_function(public_class(type_name))][old] = new
    found = {}
    for _, obj, _ in public_callables():
        target = obj.__init__ if inspect.isclass(obj) else obj
        renamed = getattr(target, RENAMED_ATTRIBUTE, None)
        if renamed:
            found[called_function(obj)] = renamed

    assert found == dict(expected)


@needs_adr
@pytest.mark.parametrize(("name", "old", "new"), appendix_c()[0])
def test_an_old_keyword_warns_and_keeps_the_outcome_of_the_new(
    name: str, old: str, new: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    make_target = _call_target(name)
    slots = positional_slots(resolve(name)[1])

    def call(keyword: str) -> Any:
        target = make_target()
        positional, options = _arguments(name, target, tmp_path)
        arguments = {**dict(zip(slots, positional)), **options}
        value = NEW_VALUES[new] if new in NEW_VALUES else arguments[new]
        arguments.pop(new, None)
        return target(**arguments, **{keyword: value})

    old_result, _, old_warnings = _outcome(lambda: call(old))
    new_result, _, new_warnings = _outcome(lambda: call(new))

    expected = RAISES.get(name)
    if name in NEEDS and importlib.util.find_spec(NEEDS[name]) is None:
        expected = ImportError
    if expected is None:
        assert not isinstance(new_result, BaseException), repr(new_result)
    else:
        assert isinstance(new_result, expected), repr(new_result)
    head = f"{shown_name(resolve(name)[1])}({old}=...) is deprecated and will be removed"
    renames = [w for w in old_warnings if w[1].startswith(head)]
    assert [category for category, _ in renames] == ["FutureWarning"]
    assert [w for w in old_warnings if w not in renames] == new_warnings
    assert same(old_result, new_result), (old_result, new_result)


@needs_adr
@pytest.mark.parametrize(("type_name", "old", "new"), appendix_c()[1])
def test_an_old_field_warns_reads_the_new_one_and_is_stored_beside_it(
    type_name: str, old: str, new: str
) -> None:
    cls = public_class(type_name)
    names = [field.name for field in dataclasses.fields(cls)]
    instance = object.__new__(cls)
    for number, field_name in enumerate(names):
        object.__setattr__(instance, field_name, number)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = getattr(instance, old)
    stored = instance.to_dict()

    assert new in names and old not in names
    assert isinstance(inspect.getattr_static(cls, old), RenamedField)
    assert value == names.index(new)
    assert [str(w.message) for w in caught] == [
        f"{type_name}.{old} is deprecated and will be removed in temporalcv 3.0.0. The field "
        f"is named {new}: read {new}"
    ]
    assert stored[old] == stored[new] == names.index(new)
    assert list(stored).index(old) == list(stored).index(new) + 1


@needs_adr
@pytest.mark.parametrize(("type_name", "old", "new"), appendix_c()[1])
def test_a_result_built_with_an_old_field_keyword_warns_and_equals_the_new(
    type_name: str, old: str, new: str
) -> None:
    cls = public_class(type_name)
    values: dict[str, Any] = {field.name: field.name for field in dataclasses.fields(cls)}
    values[new] = 4
    by_old = {(old if name == new else name): value for name, value in values.items()}

    built, _, found = _outcome(lambda: cls(**by_old))
    expected = cls(**values)

    assert found == [
        (
            "FutureWarning",
            f"{type_name}({old}=...) is deprecated and will be removed in temporalcv 3.0.0. "
            f"The parameter is named {new}: pass {new}=...",
        )
    ]
    assert [getattr(built, f.name) for f in dataclasses.fields(cls)] == [
        getattr(expected, f.name) for f in dataclasses.fields(cls)
    ]


# Each renamed field's position in 2.5.0 and that release's number of fields: a frozen dataclass
# with slots pickles its values as a list, in field order
FIELDS_OF_2_5_0 = {
    "DMTestResult": (2, 9),
    "CWTestResult": (2, 11),
    "EncompassingTestResult": (7, 8),
    "RealityCheckResult": (6, 8),
    "SPATestResult": (8, 10),
    "WildBootstrapResult": (4, 9),
}


@needs_adr
@pytest.mark.parametrize(("type_name", "old", "new"), appendix_c()[1])
def test_a_result_pickled_by_2_5_0_loads_into_the_renamed_field(
    type_name: str, old: str, new: str
) -> None:
    cls = public_class(type_name)
    position, count = FIELDS_OF_2_5_0[type_name]
    loaded = object.__new__(cls)

    loaded.__setstate__(list(range(count)))

    assert getattr(loaded, new) == position


# ---------------------------------------------------------------------------------------
# The seed
# ---------------------------------------------------------------------------------------


def test_both_names_of_a_parameter_raise() -> None:
    from temporalcv.statistical_tests import dm_test

    errors = np.random.default_rng(0).standard_normal((2, 60))
    with pytest.raises(TypeError, match="dm_test got h and horizon, two names of one parameter"):
        dm_test(errors_1=errors[0], errors_2=errors[1], h=2, horizon=2)  # type: ignore[call-arg]


@needs_adr
@pytest.mark.parametrize("name", sorted({name for name, _, new in appendix_c()[0] if new == "rng"}))
def test_a_generator_is_taken_where_a_seed_was(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    target = _call_target(name)()
    positional, options = _arguments(name, target, tmp_path)
    arguments = {**dict(zip(positional_slots(resolve(name)[1]), positional)), **options}
    arguments["rng"] = np.random.default_rng(7)

    result, _, others = _outcome(lambda: target(**arguments))

    if name in NEEDS and importlib.util.find_spec(NEEDS[name]) is None:
        assert isinstance(result, ImportError)
    else:
        assert not isinstance(result, BaseException), repr(result)
    assert not [w for w in others if "RandomState" in w[1]]


def test_a_random_state_seed_warns_and_draws_as_before() -> None:
    """``default_rng`` converts a RandomState on recent NumPy, which ``rng`` does with a warning."""
    from temporalcv.inference import wild_cluster_bootstrap

    statistics = np.random.default_rng(1).standard_normal(8)
    try:
        before = np.random.default_rng(np.random.RandomState(3))
    except TypeError:
        with pytest.raises(TypeError, match=r"rng takes None, an int .*default_rng\(seed\)"):
            wild_cluster_bootstrap(statistics, rng=np.random.RandomState(3))  # type: ignore[arg-type]
        return
    expected = wild_cluster_bootstrap(statistics, rng=before)

    with pytest.warns(FutureWarning, match="A numpy.random.RandomState seed is deprecated"):
        result = wild_cluster_bootstrap(statistics, rng=np.random.RandomState(3))  # type: ignore[arg-type]

    assert same(result, expected)


def test_a_bagger_refuses_a_random_state_when_it_fits_as_it_did() -> None:
    from sklearn.linear_model import Ridge

    from temporalcv.bagging import create_block_bagger

    bagger = create_block_bagger(Ridge(), n_estimators=3, rng=np.random.RandomState(0))  # type: ignore[arg-type]
    X = np.arange(40.0).reshape(20, 2)

    with pytest.raises(TypeError, match="rng takes None, an int or a numpy.random.Generator"):
        bagger.fit(X, X[:, 0])
