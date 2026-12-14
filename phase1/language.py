"""Binary logic for Phase 1."""

from itertools import product
from operator import and_, or_, xor

BITS = ("0", "1")
OPERATORS = {"&&": and_, "||": or_, "^": xor}
TOKENS = (*BITS, *OPERATORS, "=", "<EOS>")
TOKEN_IDS = {token: index for index, token in enumerate(TOKENS)}


def value(term: str) -> int:
    """Evaluate a bit or an expression, strictly left to right."""
    tokens = term.split()
    if not tokens or len(tokens) % 2 == 0 or tokens[0] not in BITS:
        raise ValueError(f"Invalid logic term {term!r}")

    result = int(tokens[0])
    for op, bit in zip(tokens[1::2], tokens[2::2]):
        if op not in OPERATORS or bit not in BITS:
            raise ValueError(f"Invalid operation {op!r} {bit!r}")
        result = OPERATORS[op](result, int(bit))
    return result


def expression_bank(max_operators: int = 4) -> dict[int, list[str]]:
    """Group terms by value, including the two zero-operator literals."""
    if max_operators < 0:
        raise ValueError("Operator count cannot be negative")
    bank = {0: ["0"], 1: ["1"]}
    steps = [f"{op} {bit}" for op in OPERATORS for bit in BITS]
    for n in range(1, max_operators + 1):
        for parts in product(BITS, *([steps] * n)):
            expression = " ".join(parts)
            bank[value(expression)].append(expression)
    return bank


def is_true(sentence: str) -> bool:
    """Check all terms in an equality. Malformed sentences raise ValueError."""
    terms = " ".join(sentence.split()).split(" = ")
    if len(terms) < 2:
        raise ValueError("Expected an equality")
    return len({value(term) for term in terms}) == 1


def encode(sentence: str, *, allow_false: bool = False) -> list[int]:
    """Require valid syntax. False equalities need an explicit opt-in."""
    if "=" not in sentence:
        value(sentence)
    elif not is_true(sentence) and not allow_false:
        raise ValueError("Training expressions must have equal values")
    return [TOKEN_IDS[token] for token in (*sentence.split(), "<EOS>")]
