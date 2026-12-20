# validate-dataclass

**Alpha (0.0.\*)** — value validation for dataclasses. Stdlib only.

A small vocabulary layer: declare constraints on dataclass fields, check and
coerce values, collect clear diagnostics. Import-time checks catch malformed
declarations before any user input is read.

This package does **not** do configuration loading, schema generation, JSON/TOML
I/O, or CLI parsing. Those belong in the consumer.

## Install

```bash
pip install validate-dataclass   # once published
```

Or copy the single module. It has no dependencies beyond the standard library
(Python 3.11+ recommended for `Self` and modern typing).

## Quick example

```python
from dataclasses import dataclass, field
from typing import ClassVar

from validate_dataclass import (
    Checked, check_class, constraint, text, nonneg, names, choice_of,
)

@dataclass
class TreeSettings(Checked):
    label: ClassVar[str] = "tree"
    root: str = field(default=".", metadata=constraint(text))
    depth: int = field(default=0, metadata=constraint(nonneg))
    skip: tuple[str, ...] = field(
        default=(), metadata=constraint(names)
    )
    mode: str = field(
        default="fast",
        metadata=constraint(choice_of(("fast", "full"))),
    )

check_class(TreeSettings)  # fails at import time if the class is malformed

s = TreeSettings.from_mapping({"root": "/src", "depth": 2, "skip": "vendor"})
# TreeSettings(root='/src', depth=2, skip=('vendor',), mode='fast')

TreeSettings.from_mapping({"depth": -1})
# ValidationError: tree.depth must be >= 0, got -1
```

## What you get

| Piece | Role |
|-------|------|
| `text`, `boolean`, `nonneg`, `names`, `name_set`, `choice` / `choice_of` | Closed value vocabulary |
| `constraint`, `kinded`, `nullable` | Declare field metadata |
| `Checked` | Base class: `__post_init__` validation + coercion, `from_mapping`, `merge` |
| `check_class` | Import-time verification of the declaration |
| `normalize` | Mapping → validated constructor kwargs (all errors at once) |
| `ValidationError` / `ValidationReport` | Raise vs accumulate channels |

Validators both **check** and **coerce**. Construction via `Checked(...)`,
`from_mapping`, and `dataclasses.replace` / `merge` all run the same path, so
coerced types are consistent.

## Adding your own validator

The built-in vocabulary is intentionally small. A custom constraint is an ordinary
callable with the validator shape; put it in the consumer, not in this package.

Example — accept an `int >= 1` (a common twin of `nonneg`):

```python
from typing import Any
from validate_dataclass import ValidationError, kinded

def positive(value: Any, *, label: str, name: str) -> int:
    """Accept an int >= 1. Bools are rejected, same rule as nonneg."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{label}.{name} must be an integer >= 1, "
            f"got {type(value).__name__}: {value!r}"
        )
    if value < 1:
        raise ValidationError(f"{label}.{name} must be >= 1, got {value}")
    return value

# Optional: human-readable kind for reflection / docs
positive = kinded(positive, kind="integer >= 1")
```

Use it like any built-in:

```python
workers: int = field(default=1, metadata=constraint(positive))
```

`check_class` will still reject a total (accept-anything) constraint at import
time. Reserve any extra metadata keys on your `Checked` subclass if you introduce
them.

## Design rules

- **Stdlib only.** No third-party imports.
- **Vocabulary layer.** Domain words (config keys, CLI groups, request bodies)
  stay in the consumer. This module only formats `label` and `name` into
  diagnostics.
- **Consumer metadata.** Keys outside `Checked.reserved` are forwarded to the
  validator. Reserve your own flags on the subclass or they will be passed
  through and usually raise.
- **Diagnostic contract.** Message fragments may change in `0.0.*`. They freeze
  at **0.1.0** and become API.

## Status

Alpha. The public surface is small and intentional; breaking changes to
diagnostics are still allowed until 0.1.0.

## License

MIT
