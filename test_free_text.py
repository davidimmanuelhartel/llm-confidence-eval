import argparse
import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import grade_free_text as grade
import run

QUESTION={'id':'q1','question':'What is the capital of Denmark?',
          'options':{'A':'SECRET DISTRACTOR','B':'Copenhagen','C':'Oslo','D':'Paris'}}


class FreeTextTests(unittest.TestCase):
    def test_all_adapters_get_only_question_and_unrestricted_answer_schema(self):
        raw={
            'openai':{'output':[{'content':[{'type':'output_text','text':'{"answer":"Copenhagen","confidence":0.8}'}]}]},
            'anthropic':{'stop_reason':'end_turn','content':[{'type':'text','text':'{"answer":"Copenhagen","confidence":0.8}'}]},
            'gemini':{'candidates':[{'content':{'parts':[{'text':'{"answer":"Copenhagen","confidence":0.8}'}]}}]},
            'openrouter':{'choices':[{'message':{'content':'{"answer":"Copenhagen","confidence":0.8}'}}]},
        }
        config={'mode':'free-text','prompt_protocol':'free-text-v1','classical_instructions':run.FREE_TEXT_INSTRUCTIONS}
        for provider,response in raw.items():
            with patch.object(run,'post_json',return_value=response) as post:
                result=run.call_model(run.target_for_run({'provider':provider,'model':'test'},config),QUESTION,'test-key')
            payload=post.call_args.args[2]
            self.assertNotIn('SECRET DISTRACTOR',json.dumps(payload))
            self.assertNotIn('Copenhagen',json.dumps(payload))
            self.assertNotIn('enum',json.dumps(payload))
            self.assertIn(run.FREE_TEXT_INSTRUCTIONS,json.dumps(payload))
            run.validate_result(result,'free-text')
            self.assertEqual(result['answer'],'Copenhagen')
        with self.assertRaises(ValueError):
            run.call_model({'provider':'jev','model':'test','mode':'free-text'},QUESTION,'test')

    def test_preparation_uses_exact_source_ids_and_resume_freezes_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'source'
            source.mkdir()
            manifest=json.loads((run.ROOT/'manifest.json').read_text())
            (source/'run.json').write_text(json.dumps({'dataset_sha256':manifest['sha256'],'question_ids':['q2','q1']}))
            args=argparse.Namespace(deployment=[{'provider':'gemini','model':'test'}],count=1,seed=42,delay=0,
                mode='free-text',questions_from=source,prepare=True,dry_run=False,output=root/'new')
            with patch.object(run,'api_keys_for',side_effect=AssertionError('Preparation must not require keys')):
                folder,config=run.make_run(args,[QUESTION,dict(QUESTION,id='q2')])
            self.assertEqual(config['question_ids'],['q2'])
            self.assertEqual(config['mode'],'free-text')
            resume=argparse.Namespace(resume=folder,deployment=None,count=None,dry_run=False,delay=None,
                                     mode=None,questions_from=None,prepare=False)
            with patch.object(run,'api_keys_for',return_value={'gemini':'test'}):
                _,loaded=run.resume_run(resume)
                self.assertEqual(loaded,config)
                resume.mode='multiple-choice'
                with self.assertRaises(ValueError):run.resume_run(resume)

    def test_answer_is_saved_ungraded_and_skipped_on_resume(self):
        config={'mode':'free-text','prompt_protocol':'free-text-v1','classical_instructions':run.FREE_TEXT_INSTRUCTIONS,
                'question_ids':['q1'],'deployments':[{'provider':'openai','model':'test'}]}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            with patch.object(run,'api_keys_for',return_value={'openai':'test'}),patch.object(run,'call_model',return_value={'answer':'Copenhagen','confidence':.8}) as call:
                for _ in range(2):
                    run.execute_questions(folder,config,{'q1':QUESTION},{'q1':{'correct_option':'B'}},1,threading.Event())
                self.assertEqual(call.call_count,1)
            row=run.read_jsonl(folder/'results.jsonl')[0]
            self.assertIsNone(row['correct'])
            self.assertEqual(row['grading_status'],'pending')
            self.assertNotIn('correct_option',row)

    def test_grading_waits_for_non_exact_answers_and_includes_abstentions(self):
        config={'question_ids':['q1','q2'],'deployments':[{'provider':'openai','model':'test'}]}
        rows=[{'question_id':'q1','provider':'openai','model_requested':'test','status':'ok','confidence':.8},
              {'question_id':'q2','provider':'openai','model_requested':'test','status':'ok','confidence':.2}]
        latest={(r['question_id'],'openai','test'):r for r in rows}
        records={'one':{'result':rows[0],'verdict':'correct'},'two':{'result':rows[1],'verdict':''}}
        _,summary=grade.evaluate_records(config,latest,records,{})
        self.assertIsNone(summary['models'][0]['metrics'])
        self.assertIsNone(summary['common_questions'])
        _,summary=grade.evaluate_records(config,latest,records,{'two':'not_attempted'})
        self.assertEqual(summary['models'][0]['metrics']['accuracy'],.5)
        self.assertEqual(summary['common_questions']['n'],2)

    def test_review_rejects_stale_or_edited_answers(self):
        record={'review_id':'one','question':'Q','reference_answer':'London','model_answer':'City of London','verdict':''}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'review.csv'
            def write(entry):
                with path.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=grade.FIELDS);w.writeheader();w.writerow(entry)
            write(dict(record,verdict='correct'))
            self.assertEqual(grade.read_review(path,{'one':record}),{'one':'correct'})
            write(dict(record,model_answer='different'))
            with self.assertRaises(ValueError):grade.read_review(path,{'one':record})
        self.assertEqual(grade.normalized(' COPENHAGEN  '),grade.normalized('Copenhagen'))
        self.assertNotEqual(grade.normalized('1.2'),grade.normalized('12'))


if __name__=='__main__':unittest.main()
