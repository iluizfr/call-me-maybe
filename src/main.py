"""Read the input, call the model and write the result file."""

import sys
import json
from pathlib import Path
from typing import Any
from types import SimpleNamespace

from .decoder import Decoder, load_vocabulary
from .models import (
    FunctionCall, FunctionDefinition, read_functions, read_prompts,
    validate_call,
)


def make_context(prompt: str, functions: list[FunctionDefinition]) -> str:
    """Build a Qwen chat prompt with the available function descriptions."""
    definitions = json.dumps([f.model_dump() for f in functions])
    message = (
        'Select exactly one function for the user request and extract its '
        'arguments. Do not execute the function or calculate the result. '
        'Preserve the requested values, spelling and case. Use the exact '
        'function and parameter names and types. Return only a JSON object '
        'with name and parameters, in that order.\n'
        f'Available functions: {definitions}\n'
        f'User request: {json.dumps(prompt, ensure_ascii=False)}\n/no_think'
    )
    return (
        '<|im_start|>user\n' + message + '<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    )


def make_call(decoder: Decoder,
              prompt: str,
              functions: list[FunctionDefinition]) -> FunctionCall:
    """Let the model choose a function and fill all required arguments."""
    context = make_context(prompt, functions)
    answer = '{"name": '
    names = [function.name for function in functions]
    fragment = decoder.function_name(context + answer, names)
    name, _ = json.JSONDecoder().raw_decode(fragment.lstrip())

    function = next(f for f in functions if f.name == name)
    answer += fragment + ' "parameters": {'
    arguments = list(function.parameters.items())

    for index, (key, parameter) in enumerate(arguments):
        answer += json.dumps(key) + ': '
        delimiter = ',' if index < len(arguments) - 1 else '}}'
        answer += decoder.argument(context + answer, parameter.type, delimiter)
        if delimiter == ',':
            answer += ' '

    if not arguments:
        answer += '}}'

    result = json.loads(answer)
    call = FunctionCall(prompt=prompt, **result)
    validate_call(call, function)

    for key, parameter in function.parameters.items():
        if parameter.type == 'number':
            call.parameters[key] = float(call.parameters[key])

    return call


def load_model() -> Any:
    """Load the official SDK using its default Qwen model."""
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as error:
        raise RuntimeError(
            'Cannot import Small_LLM_Model. Check the SDK folder '
            'and run uv sync to install its dependencies. '
            f'Details: {error}'
        ) from error
    return Small_LLM_Model()


def parse_args() -> SimpleNamespace:
    """Read optional file paths from the command line."""
    paths = {
        'functions_definition': Path(
            'data/input/functions_definition.json'
        ),
        'input': Path('data/input/function_calling_tests.json'),
        'output': Path('data/output/function_calls.json'),
    }

    args = sys.argv[1:]
    i = 0

    while i < len(args):
        key = args[i][2:]

        if not args[i].startswith('--') or key not in paths:
            raise ValueError(f'Invalid argument: {args[i]}')

        if i + 1 >= len(args) or args[i + 1].startswith('--'):
            raise ValueError(f'Missing value for {args[i]}')

        paths[key] = Path(args[i + 1])
        i += 2

    return SimpleNamespace(**paths)


def main() -> int:
    """Run the application and report errors without a traceback."""
    try:
        args = parse_args()
        functions = read_functions(args.functions_definition)
        prompts = read_prompts(args.input)
        results: list[dict[str, Any]] = []

        if prompts:
            model = load_model()
            vocabulary = load_vocabulary(Path(model.get_path_to_vocab_file()))
            decoder = Decoder(model=model, vocabulary=vocabulary)

            for index, item in enumerate(prompts, start=1):
                try:
                    call = make_call(decoder, item.prompt, functions)
                except Exception as error:
                    raise RuntimeError(f'Prompt {index}: {error}') from error

                results.append(call.model_dump())
                print(f'Processed {index}/{len(prompts)}', file=sys.stderr)

        content = json.dumps(results, indent=2, allow_nan=False,
                             ensure_ascii=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + '.tmp')

        try:
            temporary.write_text(content + '\n', encoding='utf-8')
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'Results saved to {args.output}')
        return 0
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Interrupted by user', file=sys.stderr)
        return 130
