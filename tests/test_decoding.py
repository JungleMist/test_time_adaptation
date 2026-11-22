import copy
import json
import tempfile
import unittest
from pathlib import Path

from gtta.decoding import settings
from gtta.decoding.flexible import decode
from gtta.agent import run_episode
from gtta.io import ROOT, read_json, read_jsonl
from gtta.pipeline import make_split, source_files
from gtta.upstream import BFCL, docs_for


class FlexibleDecodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = docs_for(['GorillaFileSystem', 'VehicleControlAPI'])
        cls.options = settings({'mode': 'flexible'})

    def parse(self, raw):
        return decode(raw, self.docs, self.options)

    def test_format_recovery(self):
        for raw in ['[pwd()]', 'pwd()', '```python\n[pwd()]\n```',
                    "I'll check.\n[pwd()]\nDone.", '[{"name":"pwd","arguments":{}}]',
                    '{"name":"pwd","parameters":{}}']:
            with self.subTest(raw=raw):
                self.assertEqual(self.parse(raw).execution_calls(), ['pwd()'])

    def test_nested_json_and_brackets_in_strings(self):
        r = self.parse('{"name":"lockDoors","arguments":{"unlock":false,"door":["driver"]}}')
        self.assertEqual(r.status, 'calls')
        self.assertIs(r.calls[0].arguments['unlock'], False)
        r = self.parse('Writing now. [echo(content="a ] [ b", file_name="x.txt")]')
        self.assertEqual(r.calls[0].arguments['content'], 'a ] [ b')

    def test_literals_and_validation(self):
        self.assertIs(self.parse('[du(human_readable=false)]').calls[0].arguments['human_readable'], False)
        for raw in ['[du(human_readable="false")]', '[du(human_readable=1)]',
                    '[touch()]', '[touch(file_name=1)]', '[pwd(extra=1)]', '[unknown()]']:
            with self.subTest(raw=raw):
                self.assertEqual(self.parse(raw).status, 'invalid_arguments')

    def test_ambiguous_and_malformed_outputs_never_salvaged(self):
        for raw in ['[pwd()]\n[ls()]', 'Doing [pwd()] then [ls()]',
                    '[touch(file_name=file.txt)]', '[cd(folder=../dir)]',
                    '[func_name1(params_name1=params_value1...)]', '["pwd()"]',
                    '[pwd]', '[pwd(), broken [ls()]]',
                    '[echo(content=str(1))]', '[echo(content=1+2)]',
                    '[touch("x")]', '[{"name":"pwd","name":"ls"}]', '[touch(file_name="x",file_name="y")]']:
            with self.subTest(raw=raw):
                self.assertEqual(self.parse(raw).status, 'format_error')
                self.assertFalse(self.parse(raw).calls)

    def test_termination_is_not_task_success(self):
        for raw, status in [('', 'empty_response'), ('Done!', 'text_only_end'),
                            ('###STOP', 'explicit_stop'), ('[]', 'explicit_stop')]:
            self.assertEqual(self.parse(raw).status, status)
        r = self.parse('[echo(content="###STOP")]')
        self.assertEqual(r.status, 'calls')

    def test_feature_switches_and_settings(self):
        for cfg in [{'repair_attempts':True}, {'repair_attempts':3}, {'mode':'other'},
                    {'mode':'official','repair_attempts':1}, {'accept_json_calls':'yes'}, {'extra':True}]:
            with self.assertRaises(ValueError): settings(cfg)
        for key, raw in [('extract_unique_call_block','Here [pwd()]'),
                         ('accept_json_calls','[{"name":"pwd"}]'),
                         ('normalize_bare_json_constants','[du(human_readable=true)]')]:
            self.assertNotEqual(decode(raw,self.docs,{**self.options,key:False}).status,'calls')

    def test_retry_executes_only_corrected_call_and_keeps_original(self):
        cfg=read_json(ROOT / "configs/gpt_official.json")
        split=make_split(cfg)
        entry=next(r for r in read_jsonl(BFCL/'data/BFCL_v3_multi_turn_base_val.json')
                   if r['id']==split['bootstrap_dev_ids']['GorillaFileSystem'])
        entry=copy.deepcopy(entry);entry['question']=[[{'role':'user','content':'Report current directory'}]]
        class Scripted:
            def __init__(self): self.tags=[];self.replies=iter(['[touch(file_name=file.txt)]','[pwd()]','###STOP'])
            def complete(self,messages,role,tag,**kwargs):
                self.tags.append(tag);return next(self.replies)
        client=Scripted()
        log=run_episode(entry,client,4,decoding={'mode':'flexible','repair_attempts':1})
        self.assertEqual(log['tool_calls'],1)
        self.assertEqual(log['repair_requests'],1)
        first=log['turns'][0]['steps'][0]
        self.assertEqual(first['calls'],['pwd()'])
        self.assertEqual(first['assistant'],'[touch(file_name=file.txt)]')
        self.assertEqual(len(first['decode_attempts']),2)
        self.assertIn('/repair1',client.tags[1])
        self.assertEqual(log['turns'][0]['stop_reason'],'explicit_stop')

    def test_pipeline_propagates_mode_and_snapshots_nested_package(self):
        from gtta.pipeline import Pipeline, RunIdentityError, prepare
        cfg=read_json(ROOT / "configs/gpt_official.json")
        cfg['decoding']={'mode':'flexible','repair_attempts':0}
        cfg['benchmark']['domains']=['GorillaFileSystem']
        cfg['adaptation']['goals_per_domain']=1
        class Scripted:
            def complete(self,messages,role,tag,**kwargs):
                if role=='goals': return '["Report directory"]'
                return 'Here is the call: [pwd()]' if tag.endswith('step0') else '###STOP'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'config.json';split=root/'split.json'
            config.write_text(json.dumps(cfg));prepare(config,split)
            pipeline=Pipeline(config,split,root/'run',client=Scripted(),verify_fingerprints=True)
            trajectory=pipeline.explore()[0]
            self.assertEqual(trajectory['decoding']['mode'],'flexible')
            self.assertEqual(trajectory['tool_calls'],1)
            self.assertTrue((root/'run/source_snapshot/gtta/decoding/flexible.py').exists())
            cfg['decoding']['repair_attempts']=1;config.write_text(json.dumps(cfg))
            with self.assertRaises(RunIdentityError):
                Pipeline(config, split, root / 'run', client=Scripted(), verify_fingerprints=True)

    def test_nested_source_files_are_fingerprinted(self):
        self.assertIn('gtta/decoding/flexible.py',source_files())


if __name__=='__main__': unittest.main()
