"""Pydantic models shared by the whole project."""

from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field

ParamValue = Union[bool, int, float, str]


class ParameterSpec(BaseModel):
    """Type description of a parameter or of a return value."""

    model_config = ConfigDict(extra="ignore")

    type: str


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
