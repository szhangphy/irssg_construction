"""Standard-library compatibility without modifying builtins or third-party modules."""
from functools import reduce
from itertools import zip_longest
import math
import operator
import sys


def _strict_zip(*iterables):
    missing = object()
    for row in zip_longest(*iterables, fillvalue=missing):
        if any(item is missing for item in row):
            raise ValueError("Strict zip arguments have different lengths")
        yield row


if sys.version_info < (3, 10):
    strict_zip = _strict_zip
else:
    def strict_zip(*iterables):
        return zip(*iterables, strict=True)


if sys.version_info < (3, 9):
    def gcd(*values):
        return reduce(math.gcd, map(operator.index, values), 0)

    def lcm(*values):
        result = 1
        for n in map(operator.index, values):
            result = abs(result // math.gcd(result, n) * n) if result and n else 0
        return result
else:
    from math import gcd, lcm


def is_relative_to(path, parent):
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def remove_prefix(text, prefix):
    return text[len(prefix):] if text.startswith(prefix) else text
