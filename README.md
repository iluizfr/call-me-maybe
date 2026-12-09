*This project has been created as part of the 42 curriculum by lde-frei.*

# Call me maybe

## Description

This program turns a natural-language request into a structured function call.
It uses the official `llm_sdk` with Qwen/Qwen3-0.6B to choose a function and
its arguments. It does not execute the function or calculate its result.

The program reads function definitions and questions from JSON files, then
writes a JSON array with the original prompt, selected function name and
parameters. Function definitions are loaded dynamically, not hardcoded.

## Instructions

Requirements:

- Python 3.10 or newer and `uv`.
- Internet access for the initial dependency installation and Qwen model
  download (or a suitable local model cache).

The official SDK is already included in `llm_sdk/`, without modifications.
The root `pyproject.toml` declares it as a local package, so `uv sync`
installs the SDK and its own dependencies automatically. The application
uses only its public methods and default Qwen/Qwen3-0.6B constructor.

Install dependencies and generate the root `uv.lock`:

```sh
uv sync
```

The SDK's original lock file is included inside `llm_sdk/`. The root lock
file could not be generated because PyPI was unreachable in the development
environment. Run `uv sync` with network access and commit the generated
root `uv.lock`. Do not commit `.venv/`.

Run the project:

```sh
uv run python -m src
```

Or use the Makefile:

```sh
make install
make run
make lint
make debug
make clean
```

`make lint-strict` is also available. The SDK is excluded from linting because
it is external code and should not be modified for this assignment.

## Example usage

Use the default input files or specify custom paths:

```sh
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

For a question such as `What is the sum of 2 and 3?`, the expected result
would look like this (an illustrative example, not a measured model result):

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2, "b": 3}
  }
]
```

JSON numbers may be integers or decimals. An `integer` parameter accepts
only integers, while a `number` parameter accepts either form.

## Project structure

```text
call_me_maybe/
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── main.py
│   ├── models.py
│   ├── decoder.py
│   └── grammar.py
├── data/
│   └── input/
│       ├── functions_definition.json
│       └── function_calling_tests.json
├── llm_sdk/
│   ├── llm_sdk/
│   │   └── __init__.py
│   ├── pyproject.toml
│   └── uv.lock
├── .flake8
├── .gitignore
├── Makefile
├── pyproject.toml
└── README.md
```

The root `uv.lock` must be generated before submission. `data/output/` is created when the program runs and is ignored
by Git, as required by the subject.

## Algorithm explanation

The program uses constrained decoding, rather than asking the LLM to
produce JSON and trying to fix its answer afterwards.

1. Load and validate the function definitions and input prompts.
2. Send the descriptions and the question to the language model.
3. Start a JSON object with the `name` field. At every token, only prefixes
   of the available function names are accepted. A comma finishes the name.
4. Read the schema of the selected function and insert the required
   parameter keys. These keys and the surrounding structure are fixed by
   the program, rather than left for the model to invent.
5. For every parameter, request the model's logits and restrict the next
   token to one that preserves the expected JSON type. A string must have
   valid quotes and escapes. A number must follow JSON number syntax.
   Boolean and null values have a fixed set of possible spellings.
6. Start a mask with negative infinity for every score. Check tokens in
   descending order of their original scores. Unmask the first valid
   token, then select the highest masked score. This lazy greedy approach
   gives the same selected token as masking every invalid token and then
   taking the argmax, without checking all lower-scoring tokens.
7. Append the selected token ID to the model's input and repeat until the
   field and its delimiter are complete. Re-encode the context when a new
   fixed parameter key is inserted.
8. Parse the complete object, validate its keys and types and add the
   original question. Write the results only after all prompts succeed.

The grammar checks whether each candidate token keeps the current value
valid or still able to become valid. This matters because a token can
contain several characters, including quotes, commas, braces or part of a
UTF-8 character.

## Design decisions

- `models.py`: Pydantic models and input/output validation.
- `grammar.py`: small rules for strings, numbers, integers, booleans, null
  and function names.
- `decoder.py`: vocabulary loading, token scores and constrained selection.
- `main.py`: command-line arguments, prompt construction and file handling.

The LLM determines the function and every argument value. There are no
keyword rules, regular expressions that extract values from user prompts,
or hardcoded answers. The regular expressions in `grammar.py` check JSON
syntax only. The fixed JSON keys are taken directly from the input schema.

The vocabulary is loaded once. Qwen's byte-level BPE mapping is reversed to
handle leading spaces and Unicode bytes. The implementation supports common
JSON vocabulary layouts (token-to-ID, ID-to-token, list and tokenizer model
vocabulary). The SDK source confirms the public method signatures; the
actual model vocabulary still needs a live test.

The supported parameter types are `string`, `number`, `integer`, `boolean`
and `null`, including functions with no parameters. Nested arrays and
objects are not implemented. No bonus completion is claimed.

## Performance analysis

The subject requires at least 90% correct function selection and argument
extraction, 100% valid JSON and completion within five minutes on standard
hardware. The development tests use scripted logits, not Qwen. Therefore,
real-model accuracy and speed have not yet been measured.

The decoder avoids scanning every token when a high-scoring valid token is
found. The model is loaded once per run. Generation has a limit of 128
model tokens per parameter and a name limit based on its length. If no
valid continuation can be found, the program reports an error instead of
writing invalid or incomplete JSON. The output is written via a temporary
file, so an error does not replace an existing result with partial data.

Valid syntax and matching types do not guarantee semantic correctness:
the model may still choose the wrong function or extract the wrong value.
The real model must be tested against known expected results before the
performance requirements can be considered satisfied.

## Challenges faced

Token boundaries do not always align with JSON characters. The grammar
checks the entire candidate token, including any delimiters. Strings can
contain escaped quotes, backslashes and Unicode characters. Numbers need
special handling for negative values, decimal points and exponents.

The official SDK was added after initial development. Its public interface
was checked, but the actual model and dependencies could not be downloaded
in the development environment. The decoder was tested with a small scripted model that intentionally scores invalid
tokens higher than valid ones. This tests the masking logic, but it is not
a substitute for testing the official model.

## Testing strategy

Nine development tests passed using Python 3.13, NumPy and Pydantic. They
cover string escapes, partial UTF-8, invalid numbers, boolean and null
values, unknown function names, unseen schemas, empty argument objects,
malformed and duplicate definitions, vocabulary formats, missing files,
custom paths and empty input. The Python source also passed compilation.

The test file `test_call_me_maybe.py` is provided separately. Copy it to the
project root temporarily and run:

```sh
uv run python -m unittest -v test_call_me_maybe
```

Remove the development test file before submitting, as the subject says
that test programs are not submitted or graded.

Next, run `make lint` and the default input with the real SDK. Compare each
output against its expected function and arguments, and record the number
of correct results divided by the total. Measure runtime with:

```sh
time uv run python -m src
```

Flake8 and mypy were not installed in the development environment and could
not be downloaded. Their actual results are still unverified.

## Resources

- 42 subject: *call me maybe*, version 1.7.
- Python JSON documentation: https://docs.python.org/3/library/json.html
- Python regular expressions: https://docs.python.org/3/library/re.html
- Pydantic documentation: https://docs.pydantic.dev/
- NumPy documentation: https://numpy.org/doc/
- uv documentation: https://docs.astral.sh/uv/
- Qwen3 model information: https://huggingface.co/Qwen/Qwen3-0.6B

## AI Usage

AI was used to understand how a llm works, debugging ans structuring the project.