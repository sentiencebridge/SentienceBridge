"""Audit frozen Omega experiment summaries; no training or private data."""
import json, sys

FIELDS = ('n', 'correct', 'covered', 'selective_correct')

def summarize(rows):
    arms = {}
    seen = set()
    for r in rows:
        key = (r['arm'], r['noise'], r['seed'])
        if key in seen:
            raise ValueError('duplicate arm/seed')
        seen.add(key)
        n, correct, covered, selected = (r[k] for k in FIELDS)
        if (any(type(v) is not int for v in (n, correct, covered, selected))
            or n <= 0 or not 0 <= correct <= n or not 0 <= covered <= n
            or not max(0, correct + covered - n) <= selected <= min(correct, covered)):
            raise ValueError('invalid counts')
        a = arms.setdefault((r['arm'], r['noise']), [0, 0, 0, 0])
        for i, v in enumerate((n, correct, covered, selected)):
            a[i] += v
    return [dict(arm=arm, noise=noise, n=n, accuracy=correct/n,
                 coverage=covered/n, accepted_accuracy=selected/covered if covered else None,
                 correct_answer_yield=selected/n)
            for (arm,noise),(n,correct,covered,selected) in sorted(arms.items())]

if __name__ == '__main__':
    print(json.dumps(summarize(json.load(open(sys.argv[1]))), indent=2))
