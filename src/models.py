"""Validate the input files and the generated function calls."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, field_validator


class DataType(BaseModel):
    """Describe the type of an argument or a return value."""

    model_config = ConfigDict(extra='allow')
    type: Literal['string', 'number', 'integer', 'boolean', 'null']


class ReturnType(BaseModel):
    """Describe the return type without restricting unused metadata."""

    model_config = ConfigDict(extra='allow')
    type: str


class FunctionDefinition(BaseModel):
    """Describe a function available to the language model."""

    name: str
    description: str
    parameters: dict[str, DataType]
    returns: ReturnType

    @field_validator('name')
    @classmethod
    def check_name(cls, name: str) -> str:
        """Reject empty function names."""
        if not name.strip():
            raise ValueError('Function name cannot be empty')
        return name


class Prompt(BaseModel):
    """Store one question from the input file."""
    prompt: str


class FunctionCall(BaseModel):
    """Store one result using the exact required output keys."""

    model_config = ConfigDict(extra='forbid')
    prompt: str
    name: str
    parameters: dict[str, Any]


def read_json(path: Path) -> Any:
    """Read JSON from a UTF-8 file."""
    with path.open(encoding='utf-8') as file:
        return json.load(file)


def read_functions(path: Path) -> list[FunctionDefinition]:
    """Load the functions and check that their names are unique."""
    adapter: TypeAdapter[list[FunctionDefinition]] = TypeAdapter(
        list[FunctionDefinition]
    )
    data = read_json(path)
    functions = adapter.validate_python(data)
    names = [function.name for function in functions]
    if not names:
        raise ValueError('At least one function is required')
    if len(names) != len(set(names)):
        raise ValueError('Function names must be unique')
    return functions


def read_prompts(path: Path) -> list[Prompt]:
    """Load and validate the list of questions."""
    adapter = TypeAdapter(list[Prompt])
    data = read_json(path)
    prompts = adapter.validate_python(data)

    return prompts


def validate_call(call: FunctionCall, function: FunctionDefinition) -> None:
    """Check that the result has the required arguments and types."""
    types: dict[str, tuple[type, ...]] = {
        'string': (str,),
        'number': (int, float),
        'integer': (int,),
        'boolean': (bool,),
        'null': (type(None),),
    }
    if call.name != function.name:
        raise ValueError('Unknown function name')
    if call.parameters.keys() != function.parameters.keys():
        raise ValueError('Incorrect parameter names')
    for name, argument in function.parameters.items():
        if type(call.parameters[name]) not in types[argument.type]:
            raise ValueError(f'Incorrect type for parameter {name}')
