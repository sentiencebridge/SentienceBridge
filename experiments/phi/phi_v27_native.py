"""Small-domain additive recurrence tests. No access to answers or fitted host parameters."""
from collections import Counter
from itertools import product
import json
import random


def continuation(prefix, modulus):
    """Fit one constant first difference. Subsequent observed transitions must agree."""
    if type(modulus) is not int or not 2 <= modulus <= 101 or not 2 <= len(prefix) <= 64:
        return None
    if any(type(x) is not int or not 0 <= x < modulus for x in prefix):
        return None
    delta = (prefix[1] - prefix[0]) % modulus
    if any((b - a) % modulus != delta for a, b in zip(prefix[1:], prefix[2:])):
        return None
    return (prefix[-1] + delta) % modulus


def line_vote(evidence, target, minimum=2):
    """Use disjoint pairs on the four lines through a hidden point of the ternary plane."""
    if target in evidence or any(type(k) is not int or k not in range(9)
                                 for k in [target, *evidence, *evidence.values()]):
        raise ValueError("invalid visible table")
    a, b = divmod(target, 3)
    votes = Counter()
    for x, y in ((1, 0), (0, 1), (1, 1), (1, 2)):
        pair = [3 * ((a + t*x) % 3) + (b + t*y) % 3 for t in (1, 2)]
        if not all(k in evidence for k in pair):
            continue
        p, q = (evidence[k] for k in pair)
        hi = continuation([p // 3, q // 3], 3)
        lo = continuation([p % 3, q % 3], 3)
        votes[3 * hi + lo] += 1
    winners = [v for v, count in votes.items() if count >= minimum]
    return winners[0] if len(winners) == 1 else None


def endpoint(prefix, prop):
    """Kronos property forecast. Only predicted prefix values may enter the fit."""
    if type(prop) is not int or prop not in range(3) or len(prefix) < 3:
        return None
    value = continuation(prefix, (6, 3, 5)[prop])
    if value is None:
        return None
    if prop == 2:
        return 0 if value < prefix[0] else 2 if value > prefix[0] else 1
    return 3 if value == prefix[0] else 4


if __name__ == '__main__':
    rng = random.Random(27088)
    correct = rejected = 0
    for m in (3, 5, 6, 9, 101):
        for _ in range(64):
            a, d = rng.randrange(m), rng.randrange(m)
            seq = [(a+i*d) % m for i in range(9)]
            correct += continuation(seq[:-1], m) == seq[-1]
            seq[4] = (seq[4]+1) % m
            rejected += continuation(seq[:-1], m) is None
    assert correct == rejected == 320
    assert continuation([1, True], 3) is None
    assert endpoint([0, 1, 2], 1) == 3 and endpoint([3, 4, 0], 2) == 0
    assert endpoint([1, 2], 0) is None and line_vote({0: 0, 1: 1}, 2) is None
    # The rule threshold is fixed before evaluation. Corruptions never see the target.
    rows = []
    for visible in (7, 8):
        for errors in (0, 1, 2, 3):
            arms = {str(k): dict(accepted=0, wrong=0) for k in (2, 3)}
            for _ in range(512):
                a, b, c, d, u, v = [rng.randrange(3) for _ in range(6)]
                table = [3*((a*i+b*j+u)%3)+(c*i+d*j+v)%3 for i,j in product(range(3),repeat=2)]
                target, *ids = rng.sample(range(9), visible+1)
                obs = {i:table[i] for i in ids}
                for j in ids[:errors]:
                    obs[j] = (obs[j]+rng.randrange(1,9)) % 9
                for key, counters in arms.items():
                    pred = line_vote(obs, target, int(key))
                    counters['accepted'] += pred is not None
                    counters['wrong'] += pred is not None and pred != table[target]
            assert arms['3']['accepted'] <= arms['2']['accepted']
            if errors == 0:
                assert all(x == dict(accepted=512, wrong=0) for x in arms.values())
            rows.append(dict(visible=visible, errors=errors, n=512, arms=arms))
    print(json.dumps(dict(protocol='phi-v27-confirm', exact=correct, rejected=rejected, rows=rows)))
