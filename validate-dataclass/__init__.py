# SPDX-License-Identifier: MIT
# Copyright 2026 the checked authors
"""Value validation for dataclasses — the vocabulary layer.

This module knows how to *check* values.  It does not know what a value is for.
No file I/O, no JSON, no config key names, no version string, no package
vocabulary beyond ``label`` — which is the point: a consumer decides what a
label means (a config section, a CLI group, a request body), and this module
only formats it into diagnostics.

The dependency rule
===================
::

    validate_dataclass        stdlib only
         ^
    consumer                  declares defaults, imports the vocabulary
         ^
    cli, ...

Nothing here may import from its consumers.  If a name in this module needs a
domain word to make sense, it belongs in the consumer, not here.

The validator protocol
=====================
A validator is a callable with this shape::

    validator(value, *, label: str, name: str, **opts) -> coerced_value

``label`` and ``name`` are always passed as keyword arguments; ``opts`` are
whatever extra keys the field's metadata carries.  Everything except the keys
listed in :attr:`Checked.reserved` is forwarded verbatim, so a consumer can put
its own domain-specific options in field metadata and read them in its own
validators.

Constraints are declared in ``dataclasses.Field.metadata``::

    source_dir: str = field(default=".", metadata=constraint(text))

Because :func:`check_class` runs at import time, a malformed declaration (a
field with no constraint, a class with no label, a validator that accepts
everything) fails loudly before any user input is read.

Two channels for "something is wrong"
=====================================
:class:`ValidationError` carries findings by **raising** — the loader's channel.
:class:`ValidationReport` carries findings by **accumulating** — a phase's
channel, so one run reports every problem instead of one per problem.  They are
unrelated types; :func:`normalize` bridges them by collecting per-field raises
into one exception whose ``findings`` has one entry per bad value.

A consumer that wants its own exception type **subclasses** ``ValidationError``
and names it in ``Checked.error``; :meth:`Checked._validate_self` and
:func:`normalize` catch ``ValidationError`` and re-raise the consumer's type, so
nothing escapes the boundary and nothing is caught by accident.

The persistence flag
====================
``config_backed=False`` in a field's metadata marks *per-invocation state*: the
field has a default, but does not belong in the persisted block a consumer
writes out.  The key is consumer vocabulary — it is deliberately **not** in
:data:`Checked.reserved`, so a consumer that uses it must reserve it for itself
(otherwise the flag is forwarded to every validator and raises ``TypeError`` on
the first construction).

This module does not interpret ``config_backed``.  A consumer that needs
reflection helpers for it (e.g. listing only the persisted keys) should build
them on top of :func:`fields_of` and :func:`field_options`.

The diagnostic contract
======================
While the package is in the 0.0.* (alpha) series the diagnostic fragments may
still change.  At **0.1.0** they freeze and become API: consumers may assert on
``{label}``, ``{name}`` and ``type(value).__name__``, not on the prose around
them.  Reword one of them only with a version bump after 0.1.0:

* ``"{label}.{name} must be a string, got {type}: {value!r}"``
* ``"{label}.{name} must not be empty"``
* ``"{label}.{name} must be a boolean, got {type}: {value!r}"``
* ``"{label}.{name} must be an integer >= 0, got {type}: {value!r}"``
* ``"{label}.{name} must be >= 0, got {value}"``
* ``"{label}.{name} must be a string or a sequence of strings, got {type}"``
* ``"{label}.{name}[{i}] must be a non-empty string: {item!r}"``
* ``"{label}.{name} must be one of {choices}, got {value!r}"``
* ``"Unknown {label} key {key!r} (ignored)"``

The load-bearing fragments are ``{label}``, ``{name}`` and
``type(value).__name__``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, Field, dataclass, field, fields, replace
from typing import Any, ClassVar, Protocol, Self

__version__: str = "0.0.1"

__all__ = [
    "__version__",
    # findings
    "ValidationError",
    "ValidationReport",
    # declaration
    "Validator",
    "constraint",
    "kinded",
    "nullable",
    # the value vocabulary
    "text",
    "boolean",
    "nonneg",
    "names",
    "name_set",
    "choice",
    "choice_of",
    # reflection over fields
    "fields_of",
    "field_kind",
    "field_options",
    "check_class",
    "normalize",
    "replace_fields",
    # base class
    "Checked",
]


# ─── findings ─────────────────────────────────────────────────────────────────


class ValidationError(Exception):
    """One or more findings about a value, delivered by raising.

    Accepts several findings so a value with three problems reports three, not
    three round trips.  :attr:`findings` is normalised to at least one element,
    which keeps :func:`str` total: it never raises and never returns ``None``.
    (A findings-less ``ValidationError()`` is a programming bug; this only
    guarantees that printing it is well-defined, not that it is meaningful.)

    Consumers that want their own exception type should **subclass** this rather
    than substitute an unrelated one: :meth:`Checked._validate_self` and
    :func:`normalize` catch this class, so a sibling type would escape them.
    """

    findings: list[str]

    def __init__(self, *findings: str) -> None:
        super().__init__(*findings)
        self.findings = [f for f in findings if f] or [""]

    def __str__(self) -> str:
        return "\n  ".join(self.findings)


@dataclass
class ValidationReport:
    """All findings of one validation run, accumulated.

    The counterpart to :class:`ValidationError`: a producer fills it in, the
    caller decides severity.  Keeping it here means there is exactly one such
    type in the system.

    errors:    problems → the caller must refuse the input.
    warnings:  degraded-but-usable problems → the caller continues.
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_ok(self) -> bool:
        """True when there are no errors (warnings are tolerated)."""
        return not self.errors


# ─── the protocol ─────────────────────────────────────────────────────────────


class Validator(Protocol):
    """The callable shape every value constraint implements.

    ``label`` and ``name`` are keyword-only; ``opts`` carries whatever the
    field's metadata declares beyond :func:`Checked.reserved`.
    """

    def __call__(self, value: Any, *, label: str, name: str, **opts: Any) -> Any: ...


#: Metadata keys owned by this module.  Anything else a consumer puts in
#: metadata is theirs and is forwarded to the validator untouched — which is why
#: a consumer's own flag (e.g. ``config_backed=False``) must be added to its
#: class's :attr:`Checked.reserved`, not expected to be reserved here.
_RESERVED: frozenset[str] = frozenset({"validator", "kind"})


def constraint(validator: Validator, **opts: Any) -> dict[str, Any]:
    """Build one field's constraint metadata.

    Args:
        validator: The callable that checks (and coerces) the value.
        **opts: Extra keyword options, forwarded to *validator* on every call
            (e.g. ``allow_empty=True``, ``choices=(...)``, ``kind="..."``).
            A consumer may add its own keys here; this module ignores them and
            passes them through, so a domain-specific key never has to be
            reserved here.
    """
    return {"validator": validator, **opts}


def kinded(validator: Validator, kind: str) -> Validator:
    """Return *validator* wrapped with a human-readable kind description.

    A wrapper rather than an attribute assignment on the argument: the original
    stays usable, and two consumers decorating the same validator cannot observe
    each other.  :func:`field_kind` is what reads the result; metadata ``kind=``
    takes precedence over it.
    """

    def wrapped(value: Any, *, label: str, name: str, **opts: Any) -> Any:
        return validator(value, label=label, name=name, **opts)

    wrapped.kind = kind  # type: ignore[attr-defined]
    return wrapped


def nullable(validator: Validator) -> Validator:
    """Wrap a constraint so ``None`` ("not given") passes through untouched.

    Needed by any tri-state protocol: the layer that filters overrides on
    ``is not None`` cannot distinguish "unset" from a value if the value
    validator rejects ``None`` first.

    The wrapped validator's kind is preserved and suffixed with ``" or null"``,
    so a reflection layer can still describe the field.
    """

    def wrapped(value: Any, *, label: str, name: str, **opts: Any) -> Any:
        return None if value is None else validator(value, label=label, name=name, **opts)

    wrapped.kind = f"{getattr(validator, 'kind', 'any')} or null"  # type: ignore[attr-defined]
    return wrapped


# ─── the value vocabulary ─────────────────────────────────────────────────────
#
# A *closed* vocabulary cannot drift out of sync with the fields that use it,
# because the fields reference it and it never references them.


def text(value: Any, *, label: str, name: str, allow_empty: bool = False) -> str:
    """Accept a string; reject anything else.

    ``None`` is normalised to ``""`` *before* the blank check, so a null and an
    empty string get the same verdict on both the coercing and the direct path.
    """
    value = "" if value is None else value
    if not isinstance(value, str):
        raise ValidationError(
            f"{label}.{name} must be a string, got {type(value).__name__}: {value!r}"
        )
    if not allow_empty and not value.strip():
        raise ValidationError(f"{label}.{name} must not be empty")
    return value


def boolean(value: Any, *, label: str, name: str) -> bool:
    """Accept a real bool only.

    ``isinstance(1, int)`` is True, so a bare type check would let ``1`` through
    as truthy.  This is the only bool rule in the system; a consumer's private
    bool check must not disagree with it.
    """
    if not isinstance(value, bool):
        raise ValidationError(
            f"{label}.{name} must be a boolean, got {type(value).__name__}: {value!r}"
        )
    return value


def nonneg(value: Any, *, label: str, name: str) -> int:
    """Accept an int >= 0.  Bools are rejected, see :func:`boolean`.

    Named for the *constraint*, not for one use site: budgets and counts are
    both "a whole number, not negative".
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{label}.{name} must be an integer >= 0, got {type(value).__name__}: {value!r}"
        )
    if value < 0:
        raise ValidationError(f"{label}.{name} must be >= 0, got {value}")
    return value


def names(value: Any, *, label: str, name: str) -> tuple[str, ...]:
    """Accept a string or a sequence of non-blank strings, as a tuple.

    A bare string is wrapped, not rejected — a plausible typo with an obvious
    meaning.  Any non-str iterable is accepted, not just list/tuple, otherwise a
    :func:`name_set` result would be rejected by its own element validator.
    """
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        items: tuple[Any, ...] = (value,)
    else:
        try:
            items = tuple(value)
        except TypeError as e:
            raise ValidationError(
                f"{label}.{name} must be a string or a sequence of strings, "
                f"got {type(value).__name__}"
            ) from e
    for i, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise ValidationError(
                f"{label}.{name}[{i}] must be a non-empty string: {item!r}"
            )
    return items


def name_set(value: Any, *, label: str, name: str) -> frozenset[str]:
    """Accept a string or a sequence of non-blank strings, as a frozenset."""
    return frozenset(names(value, label=label, name=name))


def choice(value: Any, *, label: str, name: str, choices: tuple[Any, ...]) -> Any:
    """Accept a member of *choices*; reject anything else.

    Type-agnostic on purpose: the same constraint serves string vocabularies and
    integer ladders.  Use :func:`choice_of` to build the bound validator instead
    of repeating ``choices`` at every field.
    """
    if value not in choices:
        raise ValidationError(
            f"{label}.{name} must be one of {', '.join(map(repr, choices))}, "
            f"got {value!r}"
        )
    return value


def choice_of(choices: Iterable[Any]) -> Validator:
    """Return a :func:`choice` validator bound to *choices*.

    The bound vocabulary and its human-readable kind are derived from one
    sequence, so a bounded field is declared once.
    """
    bound: tuple[Any, ...] = tuple(choices)

    def validator(value: Any, *, label: str, name: str, **opts: Any) -> Any:
        return choice(value, label=label, name=name, choices=bound)

    return kinded(validator, kind=f"one of: {', '.join(map(repr, bound))}")


# ─── reflection over fields ───────────────────────────────────────────────────


def fields_of(cls: type) -> dict[str, Field]:
    """``{field name: dataclasses.Field}`` for one dataclass class.

    Raises whatever :func:`dataclasses.fields` raises for a non-dataclass; that
    is a programming error and is deliberately not wrapped.
    """
    return {f.name: f for f in fields(cls)}


def field_options(f: Field, reserved: frozenset[str] = _RESERVED) -> dict[str, Any]:
    """The keyword options one field declared for its validator.

    *reserved* is :attr:`Checked.reserved` for a class-derived call; the module
    default is used when reflecting over a class that has not declared one.
    """
    return {k: v for k, v in f.metadata.items() if k not in reserved}


def field_kind(f: Field) -> str:
    """The human-readable kind for one field.

    Lookup order:

    1. explicit field metadata ``kind=``;
    2. the validator callable's ``kind`` attribute (set by :func:`kinded`,
       :func:`nullable` or :func:`choice_of`);
    3. ``"any"``.
    """
    if "kind" in f.metadata:
        return str(f.metadata["kind"])
    return getattr(f.metadata.get("validator"), "kind", None) or "any"


def _validate_field(
    value: Any, f: Field, label: str, reserved: frozenset[str] = _RESERVED
) -> Any:
    """Run one field's constraint; non-reserved metadata becomes validator options."""
    return f.metadata["validator"](
        value, label=label, name=f.name, **field_options(f, reserved)
    )


#: A value that no honest constraint accepts.  :func:`check_class` feeds it to
#: every field's validator to prove the validator is not total.
_PROBE: Any = object()


def _rejects(validator: Any, opts: dict[str, Any], probe: Any) -> bool:
    """True when *validator* refuses *probe*."""
    try:
        validator(probe, label="", name="", **opts)
    except ValidationError:
        return True
    return False


def check_class(
    cls: type, *, probe: Any = _PROBE, require_default: bool = False
) -> None:
    """Fail at *import* time if a :class:`Checked` subclass is malformed.

    Four programming errors, all raised as :class:`TypeError` before any user
    input is read:

    * a field without a constraint;
    * a class without a ``label`` ClassVar;
    * with *require_default*: a field without a default — which is what makes
      "a field exists only if it has a default" checkable instead of
      aspirational;
    * with *probe* not ``None``: a constraint that accepts *probe*, i.e. one
      that would let any value through.

    The last two checks are what turn the metadata contract from hoped-for into
    verified: a typo'd ``choices=`` or a missing default fails here rather than
    on the first bad value a user supplies.  Pass ``probe=None`` for a
    vocabulary that deliberately contains a total constraint.
    """
    missing = [f.name for f in fields(cls) if "validator" not in f.metadata]
    if missing:
        raise TypeError(
            f"{cls.__name__} field(s) without constraints: {', '.join(missing)}"
        )

    label = getattr(cls, "label", None)
    if not isinstance(label, str) or not label:
        raise TypeError(f"{cls.__name__} must define a non-empty `label` ClassVar")

    if require_default:
        no_default = [f.name for f in fields(cls) if f.default is MISSING]
        if no_default:
            raise TypeError(
                f"{cls.__name__} field(s) without a default: {', '.join(no_default)}"
            )

    if probe is None:
        return

    reserved: frozenset[str] = cls.reserved
    total = sorted(
        name
        for name, f in fields_of(cls).items()
        if not _rejects(f.metadata["validator"], field_options(f, reserved), probe)
    )
    if total:
        raise TypeError(
            f"{cls.__name__} field(s) whose constraint accepts anything: "
            f"{', '.join(total)}"
        )


def normalize(
    raw: Mapping[str, Any] | None,
    *,
    cls: type,
    on_notice: Callable[[str], None] | None = None,
    error: type[ValidationError] | None = None,
    reserved: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Coerce a raw mapping into constructor keywords for *cls*.

    Collects *every* per-field problem before raising, so a mapping with three
    bad values produces three findings in one exception, not three round trips.
    Unrecognized keys are forwarded to *on_notice* as notices — forward
    compatibility is never fatal.

    Args:
        raw: The mapping to coerce; ``None`` is treated as empty.
        cls: The :class:`Checked` subclass whose fields define the allowed
            keys.  **The field name is the key**; there is no alias table here.
            ``cls.error`` and ``cls.reserved`` are the defaults for the two
            overrides below.
        on_notice: Called once per unrecognized key, or ``None`` to drop them.
        error: Exception type to raise on findings.  Default: ``cls.error``,
            which is :class:`ValidationError` unless the class overrides it.
        reserved: Metadata keys treated as machinery.  Default: ``cls.reserved``.

    Returns:
        A dict of validated keywords, safe to splat into ``cls(**...)``.

    Raises:
        ValidationError (or *error*): if any value is invalid.  All findings
            arrive in one exception, in mapping order.
    """
    known = fields_of(cls)
    label: str = cls.label
    reserved = cls.reserved if reserved is None else cls.reserved | reserved
    error_cls: type[ValidationError] = cls.error if error is None else error

    patch: dict[str, Any] = {}
    findings: list[str] = []

    for key, value in (raw or {}).items():
        f = known.get(key)
        if f is None:
            if on_notice is not None:
                on_notice(f"Unknown {label} key {key!r} (ignored)")
            continue
        try:
            # The field name *is* the key, so f.name == key today; the lookup
            # is kept so a normalised spelling stays a one-line change.
            patch[f.name] = _validate_field(value, f, label, reserved)
        except ValidationError as e:
            findings.extend(e.findings)

    if findings:
        raise error_cls(*findings)
    return patch


def replace_fields(instance: Any, patch: Mapping[str, Any]) -> Any:
    """``dataclasses.replace`` with an unknown field name → a clear error.

    ``replace()`` re-runs ``__init__`` and therefore ``__post_init__``, so a bad
    *value* is still rejected — this wrapper only improves the *unknown key*
    message, which ``replace()`` raises as an opaque ``TypeError``.
    """
    unknown = sorted(set(patch) - set(fields_of(type(instance))))
    if unknown:
        raise TypeError(
            f"{type(instance).__name__} has no field(s): {', '.join(unknown)}"
        )
    return replace(instance, **dict(patch))


# ─── the shared base ──────────────────────────────────────────────────────────


class Checked:
    """Behaviour every constraint-carrying dataclass needs; no fields of its own.

    ``__slots__ = ()`` is not decoration: ``slots=True`` on the subclass only
    suppresses ``__dict__`` if *every* class in the MRO declares ``__slots__``.
    A plain object base would silently reintroduce it.

    Three ClassVars configure a subclass, and only those three are protocol:
    ``label`` names the prefix of every finding, ``error`` names the exception
    type, and ``reserved`` names the metadata keys the machinery owns.  Anything
    else in field metadata reaches the validator untouched.
    """

    __slots__ = ()

    #: Diagnostic prefix for this class's findings.  Declared by the subclass.
    label: ClassVar[str]

    #: Exception type raised by ``__post_init__``, :meth:`from_mapping` and
    #: :meth:`merge`.  A consumer's type must subclass ``ValidationError``.
    error: ClassVar[type[ValidationError]] = ValidationError

    #: Metadata keys owned by the machinery; everything else is a validator
    #: option.  A consumer that introduces its own persistence flag (e.g.
    #: ``config_backed``) must add it here, or it is forwarded to every
    #: validator and raises ``TypeError`` on the first construction.
    reserved: ClassVar[frozenset[str]] = _RESERVED

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any] | None,
        *,
        on_notice: Callable[[str], None] | None = None,
    ) -> Self:
        """``cls(**normalize(raw, cls=cls))`` — the mapping → instance path.

        Unknown keys are notices, invalid values are one :data:`cls.error`
        carrying every finding.  The error type and reserved-key set come from
        the class, so a subclass never has to pass them.
        """
        return cls(**normalize(raw, cls=cls, on_notice=on_notice))

    def _validate_self(self) -> None:
        """Run every field's constraint against the constructed instance.

        ``dataclasses.replace()`` calls ``__init__``, which calls
        ``__post_init__``, so this covers hand-construction, :meth:`from_mapping`
        and :meth:`merge` alike — there is no unchecked path.

        A validator may raise any :class:`ValidationError`; the findings are
        collected here and re-raised once as :data:`type(self).error`, so a
        field's private validator cannot choose the exception type.
        """
        cls = type(self)
        try:
            for f in fields(self):
                checked = _validate_field(
                    getattr(self, f.name), f, cls.label, cls.reserved
                )
                # A validator *is* the coercion for its field, and a dataclass
                # only ever stores what __init__ was handed — so the checked
                # value has to be written back. Without this the coerced type
                # exists on the config path (normalize() → from_mapping) but not
                # on the direct one: `TreeSettings(extra_skips="vendor")` would
                # keep a str while `TreeSettings.from_config(...)` keeps a
                # frozenset, and the two spellings of the same input would have
                # different types.  object.__setattr__ is what lets a frozen
                # dataclass be normalised in place.
                object.__setattr__(self, f.name, checked)
        except ValidationError as e:
            raise cls.error(*e.findings) from e

    def __post_init__(self) -> None:
        self._validate_self()

    def merge(self, **overrides: Any) -> Self:
        """Apply overrides.  ``None`` means "not given", so keep the current value.

        The tri-state protocol, and the reason any flag feeding this must default
        to ``None`` rather than ``False``: a store-true flag yields ``False``
        when absent, which is indistinguishable from an explicit negation.
        """
        return replace_fields(
            self, {k: v for k, v in overrides.items() if v is not None}
        )
