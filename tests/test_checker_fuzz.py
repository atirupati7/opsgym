"""Malformed answers should produce violations, never exceptions."""

from copy import deepcopy

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opsgym import DIFFICULTIES, FAMILIES, Check, generate, get_family, roles, verify

TRAIN_SEED = 20_001
JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.sampled_from([-(2**100), 2**100])
    | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda values: st.lists(values) | st.dictionaries(st.text(), values),
    max_leaves=10,
)


@st.composite
def answers(draw, key, greedy):
    """Try an arbitrary field and a mutation that reaches past the outer shape checks."""
    value = draw(JSON)
    mutated = deepcopy(greedy)
    items = mutated[key]
    index = draw(st.integers(0, len(items) - 1))
    if isinstance(items[index], list) and items[index] and draw(st.booleans()):
        items = items[index]
        index = draw(st.integers(0, len(items) - 1))
    items[index] = value
    return {key: value}, mutated


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_checker_handles_arbitrary_answers(family, difficulty):
    task = generate(family, TRAIN_SEED, difficulty)
    fam = get_family(family)
    (key,) = fam.answer_keys()

    @settings(max_examples=25, deadline=None)
    @given(answers(key, fam.heuristic(task.instance)))
    def exercise(pair):
        for answer in pair:
            check = fam.check(task.instance, answer)
            assert isinstance(check, Check)
            # Feasibility scoring needs no reference solve, even for a valid mutation.
            score = verify(task, answer, reward_mode="feasibility")
            if not check.feasible:
                assert check.violations
                assert score.reward == 0

    exercise()


@pytest.mark.parametrize("family", roles.ROLE_FAMILIES)
@pytest.mark.parametrize("setting", roles.PUBLIC_SETTINGS)
def test_roles_verifier_handles_arbitrary_repairs(family, setting):
    # Build the solver-backed task once per setting, outside the generated examples.
    task = roles.generate(family, TRAIN_SEED, setting)
    fam = roles.get_role_family(family)

    @settings(max_examples=25, deadline=None)
    @given(answers(fam.answer_key, fam.greedy_repair(task.instance, [])))
    def exercise(pair):
        for answer in pair:
            well_formed, violations, _ = fam.check_rules(task.instance, answer)
            score = roles.verify(task, answer)
            assert isinstance(score, roles.RoleScore)
            if not well_formed or violations:
                assert score.violations
                assert score.reward == 0

    exercise()
