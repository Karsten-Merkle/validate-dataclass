"""Tests for validate_dataclass — the value vocabulary layer.

Adapted from the collect4llm.validation suite after the module was extracted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import pytest

from validate_dataclass import (
    Checked,
    ValidationError,
    ValidationReport,
    boolean,
    check_class,
    choice,
    choice_of,
    constraint,
    field_kind,
    field_options,
    fields_of,
    kinded,
    name_set,
    names,
    nonneg,
    normalize,
    nullable,
    replace_fields,
    text,
)

# ─── fixtures used throughout ────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _Thing(Checked):
    """A minimal, well-formed consumer of the vocabulary layer."""

    label: ClassVar[str] = "thing"

    name: str = field(default="x", metadata=constraint(text))
    count: int = field(default=0, metadata=constraint(nonneg))
    on: bool = field(default=False, metadata=constraint(boolean))


# ─── ValidationError ──────────────────────────────────────────────────────────


class TestValidationError:
    def test_findings_are_kept_in_order(self):
        assert ValidationError("first", "second").findings == ["first", "second"]

    def test_str_joins_findings(self):
        assert str(ValidationError("a", "b")) == "a\n  b"

    def test_findings_less_exception_is_still_printable(self):
        err = ValidationError()
        assert err.findings == [""]
        assert str(err) == ""

    def test_falsy_findings_are_dropped(self):
        assert ValidationError("a", "", None).findings == ["a"]  # type: ignore[arg-type]

    def test_it_is_an_exception(self):
        assert isinstance(ValidationError("x"), Exception)


class TestValidationReport:
    def test_is_ok_when_clean(self):
        assert ValidationReport().is_ok

    def test_is_ok_when_warnings_only(self):
        assert ValidationReport(warnings=["w1"]).is_ok

    def test_not_ok_when_errors_present(self):
        assert not ValidationReport(errors=["e1"]).is_ok

    def test_instances_do_not_share_the_default_lists(self):
        a, b = ValidationReport(), ValidationReport()
        a.errors.append("x")
        assert b.errors == []


# ─── the value vocabulary ─────────────────────────────────────────────────────


class TestText:
    def test_accepts_a_string(self):
        assert text("src", label="defaults", name="source_dir") == "src"

    def test_rejects_a_non_string(self):
        with pytest.raises(
            ValidationError,
            match=r"defaults\.source_dir must be a string, got int: 42",
        ):
            text(42, label="defaults", name="source_dir")

    def test_rejects_blank_by_default(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            text("   ", label="defaults", name="source_dir")

    def test_allow_empty_accepts_blank_and_none(self):
        assert text("", label="defaults", name="header_line", allow_empty=True) == ""
        assert text(None, label="defaults", name="header_line", allow_empty=True) == ""

    def test_none_is_blank_when_empty_is_forbidden(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            text(None, label="defaults", name="output_file")


class TestBoolean:
    @pytest.mark.parametrize("value", [True, False])
    def test_accepts_real_bools(self, value):
        assert boolean(value, label="defaults", name="dry_run") is value

    @pytest.mark.parametrize("value", [1, 0, "true", None, [], 1.0])
    def test_rejects_anything_that_is_not_a_bool(self, value):
        """``isinstance(1, int)`` is True — the type check alone would leak."""
        with pytest.raises(ValidationError, match="must be a boolean"):
            boolean(value, label="defaults", name="dry_run")


class TestNonneg:
    @pytest.mark.parametrize("value", [0, 1, 1000])
    def test_accepts_whole_numbers(self, value):
        assert nonneg(value, label="defaults", name="walk_depth") == value

    def test_rejects_negative(self):
        with pytest.raises(ValidationError, match="must be >= 0"):
            nonneg(-1, label="defaults", name="walk_depth")

    @pytest.mark.parametrize("value", [True, False, "2", 1.5, None])
    def test_rejects_non_integers(self, value):
        with pytest.raises(ValidationError, match="must be an integer >= 0"):
            nonneg(value, label="defaults", name="walk_depth")


class TestNames:
    def test_none_is_empty(self):
        assert names(None, label="t", name="projects") == ()

    def test_bare_string_is_wrapped(self):
        assert names("src", label="t", name="projects") == ("src",)

    def test_sequence_becomes_a_tuple(self):
        assert names(["a", "b"], label="t", name="projects") == ("a", "b")

    def test_any_iterable_is_accepted(self):
        """A name_set result must not be rejected by its own element validator."""
        assert sorted(names({"a", "b"}, label="t", name="projects")) == ["a", "b"]

    def test_rejects_a_blank_member(self):
        with pytest.raises(ValidationError, match=r"\[1\] must be a non-empty string"):
            names(["a", "  "], label="t", name="projects")

    def test_rejects_a_non_string_member(self):
        with pytest.raises(ValidationError, match="must be a non-empty string"):
            names(["a", 42], label="t", name="projects")

    def test_rejects_a_non_iterable(self):
        with pytest.raises(
            ValidationError,
            match="must be a string or a sequence of strings",
        ):
            names(42, label="t", name="projects")


class TestNameSet:
    def test_returns_a_frozenset(self):
        assert name_set(["a", "a", "b"], label="t", name="skips") == frozenset({"a", "b"})

    def test_wraps_a_bare_string(self):
        assert name_set("vendor", label="t", name="skips") == frozenset({"vendor"})


class TestChoice:
    def test_accepts_a_member(self):
        assert choice("a", label="t", name="template", choices=("a", "b")) == "a"

    def test_rejects_an_outsider(self):
        with pytest.raises(ValidationError, match=r"must be one of 'a', 'b'"):
            choice("c", label="t", name="template", choices=("a", "b"))

    def test_choice_of_binds_the_vocabulary(self):
        validator = choice_of(("default", "minimal"))
        assert validator("minimal", label="t", name="template") == "minimal"
        with pytest.raises(ValidationError, match="must be one of"):
            validator("bogus", label="t", name="template")

    def test_choice_of_describes_its_kind(self):
        assert "default" in getattr(choice_of(("default",)), "kind", "")


# ─── declaration helpers ──────────────────────────────────────────────────────


class TestConstraintMeta:
    def test_constraint_records_validator_and_options(self):
        meta = constraint(text, allow_empty=True)
        assert meta["validator"] is text
        assert meta["allow_empty"] is True

    def test_kind_of_a_kind_wrapper_is_visible(self):
        assert kinded(text, kind="string").kind == "string"  # type: ignore[attr-defined]
        assert kinded(text, kind="string")("x", label="l", name="n") == "x"

    def test_kind_wrapper_does_not_touch_the_original(self):
        assert not hasattr(text, "kind")

    def test_nullable_passes_none_and_validates_the_rest(self):
        validator = nullable(text)
        assert validator(None, label="defaults", name="rule") is None
        assert validator("x", label="defaults", name="rule") == "x"
        with pytest.raises(ValidationError):
            validator(42, label="defaults", name="rule")

    def test_nullable_suffixes_the_kind(self):
        assert nullable(kinded(text, kind="string")).kind == "string or null"  # type: ignore[attr-defined]

    def test_nullable_of_an_unlabelled_validator_still_has_a_kind(self):
        assert getattr(nullable(lambda v, **kw: v), "kind", "any") == "any or null"


@dataclass
class _Kinds:
    plain: str = field(default="", metadata=constraint(text))
    kinded_: str = field(default="", metadata=constraint(kinded(text, kind="string")))
    raw: int = field(default=0)


class TestFieldReflection:
    def test_field_kind_lookup_order(self):
        got = {name: field_kind(f) for name, f in fields_of(_Kinds).items()}
        assert got["plain"] == "any"  # no kind anywhere
        assert got["kinded_"] == "string"  # from the validator
        assert got["raw"] == "any"

    def test_field_kind_prefers_explicit_metadata(self):
        @dataclass
        class _Explicit:
            x: str = field(default="", metadata=constraint(text, kind="custom"))

        assert field_kind(next(iter(fields_of(_Explicit).values()))) == "custom"

    def test_field_options_hides_the_machinery(self):
        f = fields_of(_Kinds)["plain"]
        assert field_options(f) == {}
        assert field_options(f, reserved=frozenset()) == {"validator": text}


class TestCheckClass:
    def test_accepts_a_wellformed_class(self):
        check_class(_Thing)  # must not raise

    def test_requires_constraints(self):
        @dataclass
        class _Unconstrained:
            x: int = 0

        with pytest.raises(TypeError, match="without constraints"):
            check_class(_Unconstrained)

    def test_requires_a_label(self):
        @dataclass
        class _NoLabel(Checked):
            x: str = field(default="", metadata=constraint(text))

        with pytest.raises(TypeError, match="label"):
            check_class(_NoLabel)

    def test_require_default(self):
        @dataclass
        class _NoDefault(Checked):
            __slots__ = ()
            label: ClassVar[str] = "nd"
            x: str = field(metadata=constraint(text))

        with pytest.raises(TypeError, match="without a default"):
            check_class(_NoDefault, require_default=True)

    def test_a_total_constraint_is_rejected(self):
        @dataclass
        class _Total(Checked):
            __slots__ = ()
            label: ClassVar[str] = "t"
            x: object = field(
                default=None, metadata=constraint(lambda value, **kw: value)
            )

        with pytest.raises(TypeError, match="accepts anything"):
            check_class(_Total)

    def test_probe_none_skips_the_totality_check(self):
        @dataclass
        class _Total(Checked):
            __slots__ = ()
            label: ClassVar[str] = "t"
            x: object = field(
                default=None, metadata=constraint(lambda value, **kw: value)
            )

        check_class(_Total, probe=None)  # must not raise


class TestNormalize:
    def test_valid_keys_become_constructor_keywords(self):
        assert normalize({"name": "a", "count": 2}, cls=_Thing) == {
            "name": "a",
            "count": 2,
        }

    def test_none_raw_is_empty(self):
        assert normalize(None, cls=_Thing) == {}

    def test_unknown_key_is_a_notice(self):
        notices: list[str] = []
        normalize({"nope": 1}, cls=_Thing, on_notice=notices.append)
        assert notices == ["Unknown thing key 'nope' (ignored)"]

    def test_unknown_keys_are_dropped_without_a_sink(self):
        assert normalize({"nope": 1}, cls=_Thing) == {}

    def test_every_finding_arrives_in_one_exception(self):
        with pytest.raises(ValidationError) as exc:
            normalize({"name": 42, "count": -1, "on": "yes"}, cls=_Thing)
        assert len(exc.value.findings) == 3

    def test_the_error_type_comes_from_the_class(self):
        with pytest.raises(ValidationError):
            normalize({"name": 42}, cls=_Thing)

    def test_the_error_type_can_be_overridden(self):
        class Mine(ValidationError):
            pass

        with pytest.raises(Mine):
            normalize({"name": 42}, cls=_Thing, error=Mine)

    def test_reserved_can_be_widened(self):
        """A consumer's own metadata key is otherwise forwarded as a validator option."""

        @dataclass(frozen=True, slots=True)
        class _Flagged(Checked):
            label: ClassVar[str] = "flagged"
            reserved: ClassVar[frozenset[str]] = Checked.reserved | frozenset(
                {"my_flag"}
            )
            name: str = field(
                default="x", metadata=constraint(text, my_flag=False)
            )

        assert normalize({"name": "ok"}, cls=_Flagged) == {"name": "ok"}


class TestReplaceFields:
    def test_patch_is_applied(self):
        assert replace_fields(_Thing(), {"name": "y"}).name == "y"

    def test_unknown_field_is_a_clear_error(self):
        with pytest.raises(TypeError, match="has no field"):
            replace_fields(_Thing(), {"nope": 1})

    def test_a_bad_value_is_still_rejected(self):
        with pytest.raises(ValidationError):
            replace_fields(_Thing(), {"count": -1})


# ─── the shared base ──────────────────────────────────────────────────────────


class TestChecked:
    def test_construction_validates(self):
        assert _Thing().name == "x"
        with pytest.raises(ValidationError):
            _Thing(count=-1)

    def test_from_mapping(self):
        assert _Thing.from_mapping({"name": "z"}).name == "z"

    def test_from_mapping_notices(self):
        notices: list[str] = []
        _Thing.from_mapping({"nope": 1}, on_notice=notices.append)
        assert notices

    def test_merge_none_is_not_an_override(self):
        assert _Thing().merge(name=None, count=None).name == "x"

    def test_merge_false_overrides_true(self):
        assert _Thing(on=True).merge(on=False).on is False

    def test_merge_validates(self):
        with pytest.raises(ValidationError):
            _Thing().merge(count=-1)

    def test_merge_rejects_an_unknown_key(self):
        with pytest.raises(TypeError):
            _Thing().merge(nope=1)

    def test_a_consumer_may_name_its_own_error_type(self):
        class Mine(ValidationError):
            pass

        @dataclass(frozen=True, slots=True)
        class _Custom(Checked):
            label: ClassVar[str] = "custom"
            error: ClassVar[type[ValidationError]] = Mine
            name: str = field(default="x", metadata=constraint(text))

        assert _Custom().name == "x"
        with pytest.raises(Mine):
            _Custom(name=42)

    def test_reserved_defaults_to_the_machinery_keys(self):
        assert Checked.reserved == frozenset({"validator", "kind"})


# ─── gaps closed for alpha confidence ─────────────────────────────────────────


class TestUnreservedMetadata:
    """An unreserved extra key is forwarded to the validator and must fail loudly."""

    def test_unreserved_flag_raises_on_construction(self):
        @dataclass(frozen=True, slots=True)
        class _Leaky(Checked):
            label: ClassVar[str] = "leaky"
            # my_flag is NOT in reserved → handed to text() as an unexpected kwarg
            name: str = field(
                default="x", metadata=constraint(text, my_flag=False)
            )

        with pytest.raises(TypeError, match="my_flag"):
            _Leaky()


class TestCoercionConsistency:
    """Direct construction and from_mapping must land the same coerced types."""

    def test_names_coercion_matches_on_frozen(self):
        @dataclass(frozen=True, slots=True)
        class _Tags(Checked):
            label: ClassVar[str] = "tags"
            skip: tuple[str, ...] = field(
                default=(), metadata=constraint(names)
            )

        direct = _Tags(skip="vendor")
        mapped = _Tags.from_mapping({"skip": "vendor"})
        assert direct.skip == ("vendor",)
        assert mapped.skip == ("vendor",)
        assert type(direct.skip) is type(mapped.skip) is tuple

    def test_name_set_coercion_matches_on_frozen(self):
        @dataclass(frozen=True, slots=True)
        class _Skips(Checked):
            label: ClassVar[str] = "skips"
            skip: frozenset[str] = field(
                default_factory=frozenset, metadata=constraint(name_set)
            )

        direct = _Skips(skip="vendor")
        mapped = _Skips.from_mapping({"skip": ["vendor", "vendor"]})
        assert direct.skip == frozenset({"vendor"})
        assert mapped.skip == frozenset({"vendor"})


class TestChoiceNonString:
    def test_integer_ladder(self):
        validator = choice_of((1, 2, 3))
        assert validator(2, label="t", name="level") == 2
        with pytest.raises(ValidationError, match="must be one of"):
            validator(9, label="t", name="level")
        assert "1" in getattr(validator, "kind", "")


class TestDiagnosticFragments:
    """Exact substrings that freeze at 0.1.0 — keep in sync with the module docstring."""

    @pytest.mark.parametrize(
        "call, fragment",
        [
            (
                lambda: text(42, label="L", name="n"),
                "L.n must be a string, got int: 42",
            ),
            (
                lambda: text("  ", label="L", name="n"),
                "L.n must not be empty",
            ),
            (
                lambda: boolean(1, label="L", name="n"),
                "L.n must be a boolean, got int: 1",
            ),
            (
                lambda: nonneg(True, label="L", name="n"),
                "L.n must be an integer >= 0, got bool: True",
            ),
            (
                lambda: nonneg(-3, label="L", name="n"),
                "L.n must be >= 0, got -3",
            ),
            (
                lambda: names(99, label="L", name="n"),
                "L.n must be a string or a sequence of strings, got int",
            ),
            (
                lambda: names(["ok", ""], label="L", name="n"),
                "L.n[1] must be a non-empty string: ''",
            ),
            (
                lambda: choice("z", label="L", name="n", choices=("a", "b")),
                "L.n must be one of 'a', 'b', got 'z'",
            ),
        ],
    )
    def test_fragment(self, call, fragment):
        with pytest.raises(ValidationError) as ei:
            call()
        assert ei.value.findings == [fragment]

    def test_unknown_key_notice_fragment(self):
        notices: list[str] = []
        normalize({"extra": 1}, cls=_Thing, on_notice=notices.append)
        assert notices == ["Unknown thing key 'extra' (ignored)"]
