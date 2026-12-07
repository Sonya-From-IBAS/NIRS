"""Deterministic one-to-one length matching for rows already restricted to one operation."""


def paired_by_length(positives, negatives, *, text_length, row_key):
    """Yield a maximum-cardinality matching at a 1.25 caliper, preferring shorter rows and stable IDs."""
    def ordered(rows):
        decorated = [(text_length(row), row_key(row), row) for row in rows]
        if any(length <= 0 for length, _, _ in decorated):
            raise ValueError("Text lengths must be positive")
        return sorted(decorated, key=lambda item: (item[0], item[1]))

    left = ordered(positives)
    right = ordered(negatives)
    i = j = 0
    while i < len(left) and j < len(right):
        a = left[i][0]
        b = right[j][0]
        # If the shorter endpoint fails the lower bound here, it cannot match
        # any later (longer) candidate. Otherwise the earliest feasible edges
        # can be exchanged into an optimal ordered matching.
        if 5 * a < 4 * b:
            i += 1
        elif 5 * b < 4 * a:
            j += 1
        else:
            yield left[i][2], right[j][2]
            i += 1
            j += 1
