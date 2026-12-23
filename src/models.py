"""Pydantic models and helpers shared by the whole project."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

# A generated argument: a JSON value (numbers, strings, booleans, and
# arrays / objects of those for nested arguments).
ParamValue = JsonValue

PRIMITIVE_TYPES = frozenset({"number", "integer", "string", "boolean"})
SUPPORTED_TYPES = PRIMITIVE_TYPES | {"array", "object"}


class ParameterSpec(BaseModel):
    """Type description of a parameter or of a return value.

    ``items`` describes the elements of an ``array`` and ``properties`` the
    fields of an ``object``, so arguments can be nested.
    """

    model_config = ConfigDict(extra="ignore")

    type: str
    items: Optional["ParameterSpec"] = None
    properties: Optional[dict[str, "ParameterSpec"]] = None


class FunctionDefinition(BaseModel):
    """A function the system is allowed to call."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, ParameterSpec]
    returns: Optional[ParameterSpec] = None


class TestPrompt(BaseModel):
    """A natural-language request to translate into a function call."""

    __test__ = False  # not a pytest test class

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, ParamValue]


def type_label(spec: ParameterSpec) -> str:
    """Short readable type, e.g. ``number`` or ``array<string>``."""
    kind = spec.type.lower()
    if kind == "array":
        inner = type_label(spec.items) if spec.items is not None else "any"
        return f"array<{inner}>"
    if kind == "object":
        fields = ", ".join(
            f"{name}: {type_label(sub)}"
            for name, sub in (spec.properties or {}).items()
        )
        return f"object{{{fields}}}"
    return spec.type


def is_supported(spec: ParameterSpec) -> bool:
    """Tell whether a value of this type can be generated."""
    kind = spec.type.lower()
    if kind in PRIMITIVE_TYPES:
        return True
    if kind == "array":
        return spec.items is not None and is_supported(spec.items)
    if kind == "object":
        return spec.properties is not None and all(
            is_supported(sub) for sub in spec.properties.values()
        )
    return False


def default_value(spec: ParameterSpec) -> ParamValue:
    """A valid value of the given type, used when generation fails."""
    kind = spec.type.lower()
    if kind == "number":
        return 0.0
    if kind == "integer":
        return 0
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    if kind == "object":
        return {
            name: default_value(sub)
            for name, sub in (spec.properties or {}).items()
        }
    return ""
