"""Build and optionally serve a local confidence comparison report."""
import argparse
import datetime as dt
import hashlib
import json
import math
import random
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = [
    ("Jev", "jev-1.14.0-full-2026-10-24", "Choice probability"),
    ("OpenAI Decisions API", "decisions-gpt-6-luna-full-2026-10-24", "Choice probability"),
    ("GPT-6 Luna", "openai-gpt-6-luna-responses-full-2026-10-24", "Stated confidence"),
    ("Gemini 3.8 Flash", "gemini-3.8-flash-shared-prompt-2026-10-25-004309", "Stated confidence"),
    ("GPT-6.1 Sol", "openai-gpt-6.1-sol-responses-full-2026-10-24-234356", "Stated confidence"),
    ("Claude Sonnet 5.5", "claude-sonnet-5-5-full-2026-10-25", "Stated confidence"),
    ("Qwen 3.8 Flash", "qwen-no-thinking-full-2026-10-26", "Stated confidence · reasoning off"),
    ("Llama 3.3 70B", "llama-deepinfra-full-2026-10-26", "Stated confidence · DeepInfra"),
    ("DeepSeek V4.1 Flash", "deepseek-openrouter-full-2026-10-26-154452", "Stated confidence"),
    ("Grok 4.3", "grok-4.3-openrouter-full-2026-10-26", "Stated confidence"),
    ("GLM 5.3 Flash", "glm-5.3-flash-openrouter-full-2026-10-26", "Stated confidence"),
    ("Microsoft Decision-1", "microsoft-decision-1-full-2026-10-27", "Choice probability"),
    ("Liquid d1", "liquid-d1-full-2026-10-27", "Choice probability"),
    ("Mercury Decide", "mercury-decide-full-2026-10-27", "Choice probability"),
    ("Cloudflare Clef Flash", "clef-flash-full-2026-10-27", "Choice probability"),
    ("Solar Decide Flash", "solar-decide-flash-full-2026-10-27", "Choice probability"),
    ("Drex v1.5", "drex-1.5-full-2026-10-27", "Choice probability"),
    ("Drex v2.0", "drex-2.0-full-2026-10-27", "Choice probability"),
    ("Liquid d1-ultra", "liquid-d1-ultra-full-2026-10-27", "Choice probability"),
    ("Claude Haiku 5.5", "claude-haiku-5-5-full-2026-10-27", "Stated confidence"),
]


def snapshot(path):
    """An active writer may leave an incomplete final line in this snapshot."""
    raw = path.read_bytes() if path.exists() else b""
    complete = raw[:raw.rfind(b"\n") + 1]
    return [json.loads(line) for line in complete.splitlines() if line.strip()]


def wilson(correct, n):
    if not n:
        return [None, None]
    p, z = correct / n, 1.95996398454
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0, center-half), min(1, center+half)]


def groups(rows, mode):
    bins = []
    if mode in ("1", "5", "10", "20"):
        width = int(mode) / 100
        for i in range(round(1/width)):
            selected = [(p,y) for p,y in rows if min(int(p/width + 1e-10), round(1/width)-1) == i]
            bins.append((f"{round(i*width*100)}–{round((i+1)*width*100)}%", selected))
    else:
        # Keep all equal-confidence answers together, even at quantile boundaries.
        ordered = sorted(rows)
        start = 0
        for fraction in range(1, 11):
            end = max(start, math.ceil(len(rows)*fraction/10))
            while end < len(rows) and end > 0 and ordered[end][0] == ordered[end-1][0]:
                end += 1
            if end > start:
                subset = ordered[start:end]
                bins.append((f"{subset[0][0]*100:g}–{subset[-1][0]*100:g}%", subset))
            start = end
    output = []
    for label, selected in bins:
        n = len(selected)
        correct = sum(y for p,y in selected)
        output.append(dict(label=label, n=n, confidence=sum(p for p,y in selected)/n if n else None,
                           accuracy=correct/n if n else None, interval=wilson(correct, n)))
    return output


def auc(rows):
    positives = sum(y for p,y in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        return None
    counts = {}
    for p,y in rows:
        counts.setdefault(p, [0,0])[y] += 1
    lower_negatives, wins = 0, 0
    for p, (negative, positive) in sorted(counts.items()):
        wins += positive * (lower_negatives + negative/2)
        lower_negatives += negative
    return wins/(positives*negatives)


def coverage(rows):
    counts = {}
    for p,y in rows:
        counts.setdefault(p, [0,0])
        counts[p][0] += 1
        counts[p][1] += y
    result = []
    for percent in range(1, 101):
        wanted = len(rows)*percent/100
        used, correct = 0, 0
        for p,(n,k) in sorted(counts.items(), reverse=True):
            take = min(n, wanted-used)
            correct += k*take/n
            used += take
            if used >= wanted - 1e-9:
                break
        result.append(correct/wanted)
    return result


def confidence_cutoffs(rows):
    result = []
    for percent in range(101):
        selected = [(p,y) for p,y in rows if p >= percent/100]
        n = len(selected)
        correct = sum(y for p,y in selected)
        result.append(dict(cutoff=percent/100, n=n, retained=n/len(rows),
                           accuracy=correct/n if n else None,
                           confidence=sum(p for p,y in selected)/n if n else None,
                           interval=wilson(correct,n)))
    return result


def confidence_windows(rows):
    windows = []
    for start in range(91):
        low, high = start/100, (start+10)/100
        selected = [(p,y) for p,y in rows if low <= p and (p < high or (start == 90 and p == 1))]
        n = len(selected)
        correct = sum(y for p,y in selected)
        windows.append(dict(low=low, high=high, n=n,
                            confidence=sum(p for p,y in selected)/n if n else None,
                            accuracy=correct/n if n else None, interval=wilson(correct,n)))
    return windows


def metrics(rows):
    n = len(rows)
    if not n:
        return None
    accuracy = sum(y for p,y in rows)/n
    confidence = sum(p for p,y in rows)/n
    binned = {mode: groups(rows, mode) for mode in ("1", "5", "10", "20", "equal")}
    return dict(n=n, accuracy=accuracy, confidence=confidence, gap=confidence-accuracy,
                accuracy_interval=wilson(sum(y for p,y in rows), n),
                brier=sum((p-y)**2 for p,y in rows)/n, auc=auc(rows),
                baseline_brier=accuracy*(1-accuracy), bins=binned,
                ece={mode: sum(b['n']*abs(b['confidence']-b['accuracy']) for b in bins if b['n'])/n
                     for mode,bins in binned.items()}, coverage=coverage(rows), cutoffs=confidence_cutoffs(rows), windows=confidence_windows(rows))


def bootstrap(all_rows, repeats=1000):
    """Paired resampling of questions. Runs are never pooled as independent items."""
    n = len(all_rows[0])
    rng = random.Random(42)
    gaps = [[] for rows in all_rows]
    differences = {(a,b): [] for a in range(len(all_rows)) for b in range(a+1,len(all_rows))}
    for _ in range(repeats):
        sample = rng.choices(range(n), k=n)
        accuracies = []
        for m,rows in enumerate(all_rows):
            accuracies.append(sum(rows[i][1] for i in sample)/n)
            gaps[m].append(sum(rows[i][0]-rows[i][1] for i in sample)/n)
        for (a,b), values in differences.items():
            values.append(accuracies[a]-accuracies[b])
    def interval(values):
        values.sort()
        return [values[int(.025*repeats)], values[min(repeats-1,int(.975*repeats))]]
    return [interval(v) for v in gaps], [dict(a=a,b=b,interval=interval(v)) for (a,b),v in differences.items()]


def build_data():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Dataset checksum changed: {name}')
    keys = {r['id']:r for r in snapshot(ROOT/'data/answer_key.jsonl')}
    questions = snapshot(ROOT/'data/questions.jsonl')
    normalize = lambda s: ' '.join(s.casefold().split())
    structural = [q['id'] for q in questions if set(q['options']) != set('ABCD')
                  or len({normalize(v) for v in q['options'].values()}) != 4
                  or q['options'].get(keys[q['id']]['correct_option']) != keys[q['id']]['answer']]
    duplicate_questions = sum(n-1 for n in Counter(normalize(q['question']) for q in questions).values())
    models, successes = [], []
    for label, directory, method in RUNS:
        folder = ROOT/'runs'/directory
        config = json.loads((folder/'run.json').read_text())
        if config.get('mode', 'multiple-choice') != 'multiple-choice':
            raise ValueError('Free-text runs require separate grading; keep them out of the multiple-choice report')
        if config['dataset_sha256'] != manifest['sha256']:
            raise ValueError(f'Dataset mismatch in {directory}')
        if len(config['deployments']) != 1:
            raise ValueError('Report expects one deployment per run')
        target = config['deployments'][0]
        expected = set(config['question_ids'])
        latest = {}
        for row in snapshot(folder/'results.jsonl'):
            if row['question_id'] not in expected or row['provider'] != target['provider'] or row['model_requested'] != target['model']:
                raise ValueError(f'Unexpected result in {directory}')
            latest[row['question_id']] = row
        ok = {}
        for qid,r in latest.items():
            if r['status'] != 'ok':
                continue
            p = r['confidence']
            if isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 or r['answer'] not in 'ABCD' or len(r['answer'])!=1:
                raise ValueError(f'Invalid prediction: {directory}/{qid}')
            ok[qid] = (p,int(r['answer']==keys[qid]['correct_option']))
        failures = [r for r in latest.values() if r['status']!='ok']
        models.append(dict(name=label, run=directory, method=method, model=target['model'],
                           model_type=('Decision model' if target['provider'] in {'jev', 'decisions', 'openrouter-decisions'} else 'Generative LLM'),
                           total=len(expected), completed=len(ok), failed=len(failures),
                           refusals=sum('refus' in r.get('error','').lower() for r in failures),
                           pending=len(expected)-len(latest)))
        successes.append(ok)
    common = sorted(set.intersection(*(set(s) for s in successes)))
    all_rows = [[s[qid] for qid in common] for s in successes]
    for model,rows in zip(models,all_rows):
        model['metrics'] = metrics(rows)
    pairs = []
    if common:
        intervals,pairs = bootstrap(all_rows)
        for model,interval in zip(models,intervals):
            model['metrics']['gap_interval'] = interval
    # Targeted follow-up from a 24-item sample chosen before inspecting outcomes.
    review = [
        dict(id="sqa-mcq-0421", finding="The key uses an award announcement date; the ceremony took place later. The wording may conflate the two.",
             source="https://animeanime.jp/article/2008/09/24/3705.html", kind="ambiguous"),
        dict(id="sqa-mcq-0360", finding="Sources disagree on the sculpture's price and date. The original key has been retained.",
             source="https://www.firefiandre.be/artikels/michelangelos-brugse-madonna", kind="ambiguous"),
        dict(id="sqa-mcq-3475", finding="A rank question includes 'zero' alongside ordinal ranks, giving a formatting clue.", kind="weak choices"),
        dict(id="sqa-mcq-3190", finding="Distractors include unrelated people and a fictional character, making elimination easier.", kind="weak choices"),
        dict(id="sqa-mcq-0259", finding="Two distractors are unrelated to the university leadership role.", kind="weak choices"),
        dict(id="sqa-mcq-2112", finding="Distractors include unrelated people and a relationship description. The factual key still needs corroboration.", kind="follow-up"),
    ]
    ambiguous = {r['id'] for r in review if r['kind']=='ambiguous'}
    sensitivity = []
    for model,success in zip(models,successes):
        subset = [success[qid] for qid in common if qid not in ambiguous]
        if subset:
            sensitivity.append(dict(name=model['name'], n=len(subset), accuracy=sum(y for p,y in subset)/len(subset),
                                    gap=sum(p-y for p,y in subset)/len(subset)))
    return dict(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                n=len(common), provisional=any(m['pending'] for m in models), models=models,
                pairwise_accuracy=pairs, question_ids=common, dataset_version=manifest['version'],
                audit=dict(structural_flags=structural, duplicate_questions=duplicate_questions,
                           spot_check_ids=[q['id'] for q in random.Random(20261025).sample(questions,24)],
                           findings=review, unresolved_keys=['sqa-mcq-0680','sqa-mcq-3968','sqa-mcq-2112'],
                           sensitivity=sensitivity,
                           total=len(questions), scope='Format, unique choices, answer-key alignment and dataset hashes checked for every question. Factual correctness and distractor plausibility require human review.'))


def page(data):
    payload = json.dumps(data, ensure_ascii=False).replace('<','\\u003c')
    return (ROOT/'report-template.html').read_text().replace('__REPORT_DATA__',payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true', help='Refresh from saved results and serve on localhost')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--output',type=Path,default=ROOT/'reports')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = {'time':0,'data':None}
    def refresh():
        if time.monotonic()-cache['time'] > 60:
            data = build_data()
            for name,content in [('comparison.html',page(data)),('comparison.json',json.dumps(data,indent=2)+'\n')]:
                path = args.output/name
                tmp = path.with_suffix(path.suffix+'.tmp')
                tmp.write_text(content)
                tmp.replace(path)
            cache.update(time=time.monotonic(),data=data)
        return cache['data']
    refresh()
    print(f'Report: {args.output / "comparison.html"}',flush=True)
    if not args.serve:
        return
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/','/data.json'):
                self.send_error(404)
                return
            try:
                data = refresh()
                body = (json.dumps(data) if self.path=='/data.json' else page(data)).encode()
            except Exception as error:
                print(f'Report refresh failed: {error}',flush=True)
                self.send_error(500,'Report refresh failed')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/json' if self.path=='/data.json' else 'text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self,*args):
            pass
    try:
        server = HTTPServer(('127.0.0.1',args.port),Handler)
    except OSError as error:
        parser.exit(2, f"Could not start local report server: {error}\nThe HTML snapshot was saved successfully.\n")
    print(f'Open http://127.0.0.1:{args.port} — refreshes saved results every minute.',flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
