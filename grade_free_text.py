"""Export blinded answer review and evaluate free-text runs without API calls."""
import argparse
import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import evaluate
import run

FIELDS = ['review_id', 'question', 'reference_answer', 'model_answer', 'verdict']
VERDICTS = {'correct', 'incorrect', 'not_attempted'}


def normalized(text):
    # Preserve punctuation and numbers: loose matching can incorrectly accept answers.
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def review_records(folder):
    config = json.loads((folder/'run.json').read_text())
    if config.get('mode') != 'free-text':
        raise ValueError('This grader requires a free-text run')
    manifest = json.loads((run.ROOT/'manifest.json').read_text())
    if config['dataset_sha256'] != manifest['sha256']:
        raise ValueError('Dataset differs from the recorded run')
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((run.ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Dataset file changed: '+name)
    questions = {q['id']:q for q in run.read_jsonl(run.QUESTIONS)}
    keys = {q['id']:q for q in run.read_jsonl(run.KEYS)}
    identities = {(qid,t['provider'],t['model']) for qid in config['question_ids'] for t in config['deployments']}
    latest = {}
    for row in evaluate.snapshot(folder/'results.jsonl'):
        identity = (row['question_id'],row['provider'],row['model_requested'])
        if identity not in identities:
            raise ValueError('Unexpected result identity')
        latest[identity] = row
    records = {}
    for identity,row in latest.items():
        if row['status'] != 'ok':
            continue
        run.validate_result(row,'free-text')
        qid = row['question_id']
        reference = keys[qid]['answer']
        fingerprint = hashlib.sha256(json.dumps([row,reference],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        records[fingerprint] = dict(review_id=fingerprint, question=questions[qid]['question'],
                                    reference_answer=reference, model_answer=row['answer'],
                                    verdict='correct' if normalized(row['answer'])==normalized(reference) else '',
                                    result=row)
    return config,latest,records


def read_review(path, records):
    verdicts = {}
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError('Review CSV columns must be: '+', '.join(FIELDS))
        seen = set()
        for entry in reader:
            rid = entry['review_id']
            if rid in seen or rid not in records:
                raise ValueError('Duplicate, stale or unknown review ID: '+rid)
            seen.add(rid)
            for field in ['question','reference_answer','model_answer']:
                if entry[field] != records[rid][field]:
                    raise ValueError('Only edit the verdict column; changed '+field)
            label = entry['verdict'].strip().lower()
            if label and label not in VERDICTS:
                raise ValueError('Use correct, incorrect, not_attempted, or leave blank')
            if label:
                verdicts[rid] = label
    return verdicts


def evaluate_records(config, latest, records, reviewed):
    grades, models = [], []
    for rid,record in records.items():
        label = reviewed.get(rid,record['verdict'])
        if label:
            grades.append(dict(review_id=rid,verdict=label,
                               source='review_file' if rid in reviewed else 'normalized_exact_match'))
    by_id = {g['review_id']:g for g in grades}
    all_graded = True
    predictions = []
    for target in config['deployments']:
        items = [(rid,r) for rid,r in records.items() if
                 r['result']['provider']==target['provider'] and r['result']['model_requested']==target['model']]
        scored = {r['result']['question_id']:(r['result']['confidence'],int(by_id[rid]['verdict']=='correct'))
                  for rid,r in items if rid in by_id}
        predictions.append(scored)
        pending_review = len(items)-len(scored)
        all_graded &= pending_review==0
        failures = sum(r['status']!='ok' for (qid,p,m),r in latest.items() if (p,m)==(target['provider'],target['model']))
        models.append(dict(**target,expected=len(config['question_ids']),successful=len(items),failed=failures,
                           pending_requests=len(config['question_ids'])-len(items)-failures,
                           graded=len(scored),pending_review=pending_review,
                           metrics=evaluate.metrics(list(scored.values())) if not pending_review else None))
    common = sorted(set.intersection(*(set(p) for p in predictions))) if predictions else []
    paired = None
    if all_graded and common:
        paired = dict(question_ids=common,n=len(common),models=[dict(**t,metrics=evaluate.metrics([p[qid] for qid in common]))
                      for t,p in zip(config['deployments'],predictions)])
    return grades,dict(mode='free-text',generated_at=run.utc_now(),models=models,common_questions=paired,
                        note='Metrics withheld while successful answers await grading. Accuracy includes not_attempted as incorrect; API failures are reported separately. Common-question metrics use only shared, successfully answered and graded IDs.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--export',type=Path,help='Create a new blinded CSV; edit only verdicts')
    parser.add_argument('--review',type=Path,help='Import a completed or partially completed CSV')
    args=parser.parse_args()
    try:
        config,latest,records=review_records(args.run)
        # Keep earlier human grades when refreshing an evaluation as a run grows.
        existing_path=args.run/'grades.json'
        existing=json.loads(existing_path.read_text()) if existing_path.exists() else []
        reviewed={g['review_id']:g['verdict'] for g in existing
                  if g.get('source')=='review_file' and g['review_id'] in records and g['verdict'] in VERDICTS}
        if args.review:
            reviewed.update(read_review(args.review,records))
        if args.export:
            # Never overwrite a human review file.
            with args.export.open('x',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=FIELDS)
                writer.writeheader()
                for rid in sorted(records):
                    writer.writerow({k:records[rid][k] for k in FIELDS})
            print(f'Review file: {args.export} ({len(records)} answers)')
        grades,summary=evaluate_records(config,latest,records,reviewed)
        for name,data in [('grades.json',grades),('free-text-evaluation.json',summary)]:
            path=args.run/name
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
            tmp.replace(path)
        for m in summary['models']:
            print(f"{m['provider']}:{m['model']}: {m['successful']}/{m['expected']} answered; {m['graded']} graded; {m['pending_review']} need review")
        print(f"Evaluation: {args.run/'free-text-evaluation.json'}")
    except (ValueError,OSError,KeyError) as error:
        parser.exit(2,f'Error: {error}\n')


if __name__=='__main__':
    main()
