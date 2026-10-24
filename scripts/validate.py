"""Check the committed SimpleQA multiple choice dataset."""

import collections
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split()).strip(' ."“”')


def validate():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for relative, checksum in manifest['sha256'].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        require(actual == checksum, f'Checksum mismatch: {relative}')

    questions = read_jsonl(ROOT / 'data/questions.jsonl')
    keys = read_jsonl(ROOT / 'data/answer_key.jsonl')
    count = manifest['item_count']
    require(count == manifest['source']['source_records'], 'Source and dataset counts differ')
    require(len(questions) == len(keys) == count, 'Question and answer counts differ')

    expected_labels = collections.Counter()
    for index, (question, key) in enumerate(zip(questions, keys)):
        ident = f'sqa-mcq-{index + 1:04d}'
        require(question['id'] == key['id'] == ident, f'{ident}: incorrect ID or order')
        require(key['source_index'] == index, f'{ident}: incorrect source index')
        require(set(question) == {'id', 'question', 'options'}, f'{ident}: unexpected question fields')
        require(set(key) == {'id', 'correct_option', 'answer', 'source_index', 'topic', 'answer_type'},
                f'{ident}: unexpected answer fields')
        require(isinstance(question['question'], str) and question['question'].strip(), f'{ident}: empty question')
        options = question['options']
        require(list(options) == list('ABCD'), f'{ident}: incorrect choice labels')
        require(all(isinstance(value, str) and value.strip() for value in options.values()),
                f'{ident}: empty choice')
        require(len({normalized(value) for value in options.values()}) == 4,
                f'{ident}: duplicate choices')
        label = key['correct_option']
        require(label in options and options[label] == key['answer'], f'{ident}: answer mismatch')
        expected_labels[label] += 1

    require(dict(expected_labels) == manifest['correct_option_counts'], 'Choice counts differ')

    print(f'PASS: {count:,} questions, four distinct choices each, answer joins, and checksums')


if __name__ == '__main__':
    try:
        validate()
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
