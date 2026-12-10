"""Check whether a piece of JSON can still become a valid value."""

import math
import re

# Complete JSON string, including escape sequences such as \n and \u00e9.
STRING_BODY = r'(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*'
STRING = re.compile(r'"' + STRING_BODY + r'"')
STRING_PREFIX = re.compile(
    r'"' + STRING_BODY + r'(?:\\(?:u[0-9a-fA-F]{0,3})?)?'
)
INTEGER = re.compile(r'-?(?:0|[1-9][0-9]*)')
NUMBER = re.compile(
    r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
)
NUMBER_PREFIX = re.compile(
    r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?'
)
WHITESPACE = ' \t\r\n'


def delimiter_status(text: str, delimiter: str) -> tuple[bool, bool]:
    """Return whether a delimiter is a valid prefix and is complete."""
    clean_text = ''

    for char in text:
        if char not in WHITESPACE:
            clean_text += char

    valid = delimiter.startswith(clean_text)
    done = clean_text == delimiter

    return valid, done


def choice_status(
        data: bytes,
        choices: list[bytes],
        delimiter: str) -> tuple[bool, bool]:
    """Allow only prefixes of the available function names."""
    data = data.lstrip(b' \t\r\n')
    for choice in choices:
        if choice.startswith(data):
            return True, False

        if data.startswith(choice):
            try:
                rest = data[len(choice):].decode('ascii')
            except UnicodeDecodeError:
                continue

            valid, done = delimiter_status(rest, delimiter)
            if valid:
                return valid, done

    return False, False


def string_status(text: str, delimiter: str) -> tuple[bool, bool]:
    """Accept an unfinished JSON string or a closed string and delimiter."""
    match = STRING.match(text)

    if match:
        end_position = match.end()
        remaining_text = text[end_position:]
        return delimiter_status(remaining_text, delimiter)

    prefix_match = STRING_PREFIX.fullmatch(text)
    valid = bool(prefix_match)

    return valid, False


def number_status(
    text: str, kind: str, delimiter: str
) -> tuple[bool, bool]:
    """Accept JSON numbers and their incomplete prefixes."""

    pattern = INTEGER if kind == 'integer' else NUMBER
    if text == '-':
        return True, False

    match = pattern.match(text)

    if match:
        remaining_text = text[match.end():]
        if not remaining_text:
            return True, False

        valid, done = delimiter_status(remaining_text, delimiter)

        if valid:
            if kind == 'number':
                try:
                    number = float(match.group())
                    if not math.isfinite(number):
                        return False, False
                except (ValueError, OverflowError):
                    return False, False
            return valid, done

    if kind == 'number':
        prefix_match = NUMBER_PREFIX.fullmatch(text)
        if prefix_match:
            invalid_exponent = re.search(r'\.[eE]', text)
            if invalid_exponent:
                return False, False

            return True, False

    return False, False


def value_status(
    data: bytes, kind: str, delimiter: str
) -> tuple[bool, bool]:
    """Check if a token keeps the current JSON value valid."""
    data = data.lstrip(b' \t\r\n')
    if not data:
        return True, False

    if kind in ('boolean', 'null'):
        choices = [b'true', b'false'] if kind == 'boolean' else [b'null']
        return choice_status(data, choices, delimiter)

    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as error:
        if kind != 'string' or error.reason != 'unexpected end of data':
            return False, False

        text = data[:error.start].decode('utf-8')
        return bool(re.fullmatch(r'"' + STRING_BODY, text)), False

    if kind == 'string':
        return string_status(text, delimiter)

    if kind in ('number', 'integer'):
        return number_status(text, kind, delimiter)

    return False, False
