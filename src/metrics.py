from collections import Counter

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def exact_f1(rows):
    """Score (vertical, target, prediction) tuples, with F1=0 for empty support."""
    p, t, c = Counter(), Counter(), Counter()
    for vertical, target, prediction in rows:
        if vertical not in VERTICALS:
            raise ValueError("Unknown vertical")
        if not target or not prediction:
            raise ValueError("Empty target or prediction")
        p[vertical] += prediction != NONE
        t[vertical] += target != NONE
        c[vertical] += target == prediction != NONE
    scores = {
        v: 2 * c[v] / (p[v] + t[v]) if p[v] + t[v] else 0.0
        for v in VERTICALS
    }
    return scores, sum(scores.values()) / len(VERTICALS)


def validate_submission(expected_ids, rows):
    """Validate (chat_id, target_price) tuples without coercing IDs or prices."""
    expected = set(expected_ids)
    seen = set()
    for ident, price in rows:
        if not isinstance(ident, str) or ident not in expected:
            raise ValueError("Unexpected ID")
        if ident in seen:
            raise ValueError("Duplicate ID")
        if not isinstance(price, str) or not price.strip():
            raise ValueError("Empty prediction")
        seen.add(ident)
    if expected != seen:
        raise ValueError("Missing IDs")

