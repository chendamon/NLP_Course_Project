import argparse,copy,json,shutil,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import post_train as post
import launch

class PostTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)/'rl';self.cp=self.run/'checkpoints/step_000002';hf=self.cp/'hf';hf.mkdir(parents=True)
        self.cfg=dict(stage='rl',steps=2,world_size=1,fingerprint='test-fingerprint',reference_model='initial',output=str(self.run),smoke=False)
        post.write(self.run/'config.json',self.cfg);post.write(self.run/'status.json',{'status':'complete','completed_steps':2})
        for name in ['best.json','latest.json']:post.write(self.run/name,{'step':2,'checkpoint':str(self.cp)})
        post.write(self.cp/'complete.json',{'step':2,'stage':'rl','fingerprint':self.cfg['fingerprint']})
        for name in ['config.json','tokenizer.json','tokenizer_config.json']:post.write(hf/name,{'test_fixture':True})
        save_file({'model.norm.weight':torch.ones(4)},hf/'model.safetensors')
        torch.save({'step':2,'world_size':1,'fingerprint':self.cfg['fingerprint'],'reference_model':'initial','rng_states':[{}],
                    'optimizer':{'state':{0:{'step':torch.tensor(2.)}}}},self.cp/'trainer.pt')
        self.args=SimpleNamespace(gpus='0,1,2,3,4,5,6,7',threads=16,port_base=19000,gpu_wait_hours=0)
        post.STOP=False
    def test_completed_metadata_and_optimizer_checked(self):
        cfg,chosen=post.selected_checkpoints(self.run)
        self.assertEqual(len(set(chosen.values())),1)
        result=post.inspect_checkpoint(chosen['final'],cfg)
        self.assertEqual(result['optimizer_steps'],[2]);self.assertTrue(result['weights']['finite_checked'])
    def test_interrupted_training_blocks_evaluation(self):
        post.write(self.run/'status.json',{'status':'interrupted','completed_steps':2})
        with self.assertRaises(ValueError):post.selected_checkpoints(self.run)
    def test_incomplete_checkpoint_and_wrong_fingerprint_rejected(self):
        (self.cp/'complete.json').unlink()
        with self.assertRaises(FileNotFoundError):post.selected_checkpoints(self.run)
        post.write(self.cp/'complete.json',{'step':2,'stage':'rl','fingerprint':'wrong'})
        with self.assertRaises(ValueError):post.selected_checkpoints(self.run)
    def test_missing_shard_and_nonfinite_weights_rejected(self):
        post.write(self.cp/'hf/model.safetensors.index.json',{'weight_map':{'model.norm.weight':'missing.safetensors'}})
        with self.assertRaises(ValueError):post.inspect_weights(self.cp/'hf')
        (self.cp/'hf/model.safetensors.index.json').unlink()
        save_file({'model.norm.weight':torch.tensor([float('nan')])},self.cp/'hf/model.safetensors')
        with self.assertRaises(ValueError):post.inspect_weights(self.cp/'hf')
    def test_optimizer_step_mismatch_rejected(self):
        state=torch.load(self.cp/'trainer.pt',weights_only=False);state['optimizer']['state'][0]['step']=torch.tensor(1.)
        torch.save(state,self.cp/'trainer.pt')
        with self.assertRaises(ValueError):post.inspect_checkpoint(self.cp,self.cfg)
    def test_default_enable_and_smoke_optout(self):
        args=SimpleNamespace(auto_eval=None,eval_gpus=None,gpus=self.args.gpus,eval_threads=16,eval_port_base=19000,eval_gpu_wait_hours=6)
        parser=argparse.ArgumentParser()
        self.assertIsNotNone(launch.evaluation_settings(args,parser,'all',False))
        self.assertIsNone(launch.evaluation_settings(args,parser,'all',True))
        self.assertIsNone(launch.evaluation_settings(args,parser,'sft',False))
        args.auto_eval=False;self.assertIsNone(launch.evaluation_settings(args,parser,'rl',False))
    def test_reuse_guard_and_pinned_protocol_command(self):
        models={'best':Path('/same'),'final':Path('/same')}
        cmd=post.bfcl_command(models,Path('/out'),self.args)
        self.assertIn('--reuse-identical',cmd);self.assertIn('--protocol-canary',cmd)
        self.assertEqual(cmd[cmd.index('--scope')+1],'four-groups')
    def test_workflow_export_once_and_retry_without_generation(self):
        out=self.run/'post_train/step_000002';out.mkdir(parents=True);calls=[]
        def fake_call(cmd,log,env=None):
            calls.append(cmd)
            if Path(cmd[1]).name=='export.py':
                dest=Path(cmd[cmd.index('--output')+1]);shutil.copytree(self.cp/'hf',dest)
                post.write(dest/'training_provenance.json',{'checkpoint':str(self.cp),'commit':post.read(self.cp/'complete.json')})
            elif Path(cmd[1]).name=='run_compare.py':post.write(out/'bfcl/status.json',{'status':'complete'})
        fake_audit=SimpleNamespace(audit_prior=lambda:{'all_match':True})
        cfg,chosen=post.selected_checkpoints(self.run)
        with patch.object(launch,'provenance',return_value=(cfg['fingerprint'],{})),patch.dict('sys.modules',{'launch_multiturn_eval':fake_audit}),patch.object(post,'checked_call',side_effect=fake_call),patch.object(post,'wait_gpus'),patch.object(post,'historical_report') as report,patch.object(post.subprocess,'Popen'):
            post.execute(self.run,cfg,chosen,out,self.args)
            self.assertEqual(post.read(out/'status.json')['unique_models'],1)
            self.assertEqual(sum(Path(c[1]).name=='export.py' for c in calls),1)
            self.assertEqual(sum(Path(c[1]).name=='run_compare.py' for c in calls),1)
            calls.clear();post.execute(self.run,cfg,chosen,out,self.args)
            self.assertEqual(sum(Path(c[1]).name=='export.py' for c in calls),0)
            self.assertEqual(sum(Path(c[1]).name=='run_compare.py' for c in calls),0)
            self.assertEqual(report.call_count,2)
    def test_failed_checkpoint_check_never_exports(self):
        out=self.run/'post_train/step_000002';out.mkdir(parents=True);cfg,chosen=post.selected_checkpoints(self.run)
        with patch.object(launch,'provenance',return_value=('changed',{})),patch.object(post,'checked_call') as call:
            with self.assertRaises(ValueError):post.execute(self.run,cfg,chosen,out,self.args)
            call.assert_not_called();self.assertEqual(post.read(out/'status.json')['status'],'failed')

if __name__=='__main__':unittest.main()
