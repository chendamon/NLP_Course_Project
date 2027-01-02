import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run_compare import allocate, coverage, gpu_probe_env


class PipelineTests(unittest.TestCase):
    def test_gpu_probe_overrides_inherited_mask(self):
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'1'}):
            env=gpu_probe_env([4,5,6,7,0,1,2,3])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'4,5,6,7,0,1,2,3')
        self.assertEqual(env['CUDA_DEVICE_ORDER'],'PCI_BUS_ID')

    def test_selected_dataset_scope(self):
        from catalog import catalog
        jobs=catalog()
        expected={'simple_python':400,'multiple':200,'irrelevance':240,
                  'live_simple':258,'live_multiple':1053,'live_irrelevance':884}
        self.assertEqual({j['category']:j['scored_entries'] for j in jobs},expected)
        self.assertEqual(sum(j['entries'] for j in jobs),3035)
        self.assertTrue(all(j['registry']=='Qwen/Qwen3-1.7B-FC' for j in jobs))
        self.assertTrue(all(j['ids']==j['scored_ids'] for j in jobs))

    def test_deterministic_balancing_and_unique_assignment(self):
        jobs=[{'category':str(i),'weight':i+1} for i in range(23)]
        a=allocate(jobs)
        self.assertEqual(a,allocate(list(reversed(jobs))))
        self.assertEqual(sorted(j['category'] for b in a for j in b),sorted(j['category'] for j in jobs))
        weights=[sum(j['weight'] for j in b) for b in a]
        self.assertLessEqual(max(weights)-min(weights),23)

    def test_four_group_scope(self):
        from catalog import catalog
        jobs = catalog('four-groups')
        self.assertEqual(len(jobs), 16)
        self.assertEqual(sum(j['scored_entries'] for j in jobs), 4425)
        multi = [j for j in jobs if j['category'].startswith('multi_turn_')]
        self.assertEqual(len(multi), 4)
        self.assertTrue(all(j['entries'] == 200 and j['user_turns'] > 200 for j in multi))

    def test_missing_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'result'/'Qwen_Qwen3-1.7B-FC'/'non_live'/'BFCL_v4_test_result.json'
            p.parent.mkdir(parents=True)
            j={'registry':'Qwen/Qwen3-1.7B-FC','ids':['a','b']}
            p.write_text(json.dumps({'id':'a','result':'x'})+'\n')
            self.assertFalse(coverage(root,j)['complete'])
            with p.open('a') as f:f.write(json.dumps({'id':'b','result':'Error during inference: timeout'})+'\n')
            c=coverage(root,j)
            self.assertTrue(c['complete']);self.assertEqual(c['inference_error_count'],1)
            with p.open('a') as f:f.write(json.dumps({'id':'a','result':'duplicate'})+'\n')
            self.assertFalse(coverage(root,j)['complete'])

    def test_memory_prerequisites_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);j={'registry':'Qwen/Qwen3-1.7B-FC','ids':['memory_kv_0','memory_kv_prereq_0']}
            p=root/'result'/'Qwen_Qwen3-1.7B-FC'/'agentic'/'BFCL_v4_memory_kv_result.json'
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({'id':'memory_kv_0','result':'answer'})+'\n')
            self.assertFalse(coverage(root,j)['complete'])
            q=p.with_name('BFCL_v4_memory_kv_prereq_result.json')
            q.write_text(json.dumps({'id':'memory_kv_prereq_0','result':'stored'})+'\n')
            self.assertTrue(coverage(root,j)['complete'])


if __name__=='__main__':unittest.main()
