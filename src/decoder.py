import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from pydantic import BaseModel, ConfigDict

from .grammar import choice_status, value_status

Status = Callable[[bytes], tuple[bool, bool]]


def byte_table() -> dict[str, int]:
    """Reverse the byte-to-character mapping used by Qwen's BPE."""
    values = list(range(33, 127))
    values += list(range(161, 173)) + list(range(174, 256))
    characters = values.copy()
    extra = 0

    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1

    table = {}
    for char, value in zip(characters, values):
        table[chr(char)] = value

    return table


def load_vocabulary(path: Path) -> dict[int, bytes]:
    """Read the SDK vocabulary and recover the original token bytes."""
    with path.open(encoding='utf-8') as file:
        vocabulary = json.load(file)

    if isinstance(vocabulary, dict):
        model_data = vocabulary.get('model')
        if isinstance(model_data, dict) and 'vocab' in model_data:
            vocabulary = model_data['vocab']

    entries: Iterable[tuple[int, Any]]
    if isinstance(vocabulary, list):
        entries = ((index, token) for index, token in enumerate(vocabulary))

    elif isinstance(vocabulary, dict):
        if all(isinstance(value, int) for value in vocabulary.values()):
            entries = ((index, token) for token, index in vocabulary.items())
        else:
            entries = (
                (int(index), token) for index, token in vocabulary.items())

    else:
        raise ValueError('Unsupported vocabulary format')

    entries = list(entries)
    byte_encoded = any(token == 'Ġ' for _, token in entries)
    table = byte_table()
    tokens: dict[int, bytes] = {}

    for index, token in entries:
        if not isinstance(token, str) or not token:
            continue
        if token.startswith('<|') and token.endswith('|>'):
            continue

        try:
            if byte_encoded:
                tokens[index] = bytes(table[char] for char in token)
            else:
                tokens[index] = token.encode('utf-8')
        except KeyError:
            tokens[index] = token.encode('utf-8')

    if not tokens:
        raise ValueError('The vocabulary is empty')

    return tokens


class Decoder(BaseModel):
    """Hold the SDK model and select valid tokens using its scores."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Any
    vocabulary: dict[int, bytes]

    def encode(self, text: str) -> list[int]:
        """Convert the SDK tensor into a plain list of token IDs."""
        encoded = self.model.encode(text)
        if hasattr(encoded, 'tolist'):
            encoded = encoded.tolist()

        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return [int(token) for token in encoded]

    def select_token(self,
                     ids: list[int],
                     data: bytes,
                     status: Status,
                     must_finish: bool = False) -> tuple[int, bytes, bool]:
        """Mask invalid tokens and greedily choose the best valid one."""

        logits = self.model.get_logits_from_input_ids(ids)
        scores = np.asarray(logits, dtype=float)
        scores = scores.reshape(-1)
        scores = scores.copy()
        scores[~np.isfinite(scores)] = -np.inf

        masked_scores = np.full_like(scores, -np.inf)

        for index in np.argsort(-scores, kind='stable'):
            token_id = int(index)
            if scores[token_id] == -np.inf:
                break
            token = self.vocabulary.get(token_id)

            if token:
                valid, done = status(data + token)
                if valid and (done or not must_finish):
                    masked_scores[token_id] = scores[token_id]
                    winner = int(np.argmax(masked_scores))
                    return winner, token, done

        raise ValueError('No valid next token found')

    def generate(self, context: str, status: Status, limit: int) -> str:
        """Generate one JSON fragment, stopping only at a valid end."""
        ids = self.encode(context)
        data = b''
        for step in range(limit):
            token_id, token, done = self.select_token(
                ids, data, status, must_finish=(step == limit - 1))

            ids.append(token_id)
            data += token
            if done:
                return data.decode('utf-8')
        raise ValueError('Generation reached its token limit')

    def function_name(self, context: str, names: list[str]) -> str:
        """Generate a function name from the allowed list, plus a comma."""
        choices: list[bytes] = []
        for name in names:
            json_name = json.dumps(name)
            encoded_name = json_name.encode('utf-8')
            choices.append(encoded_name)

        lengths: list[int] = []
        for choice in choices:
            lengths.append(len(choice))

        max_length = max(lengths)
        limit = max_length + 8

        def validate(data: bytes) -> tuple[bool, bool]:
            return choice_status(data, choices, ",")

        return self.generate(context, validate, limit)

    def argument(self, context: str, kind: str, delimiter: str) -> str:
        """Generate a typed JSON argument and its closing delimiter."""
        return self.generate(
            context, lambda data: value_status(data, kind, delimiter), 128)
