import os
import unittest
import copy
import json
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
from core import token_logprobs,HFSampler,grpo_advantages,window_objective,sft_indices,task_for_group,collect_episode,render,load_single_reward
from protocol import format_call

class Tokenizer:
    pad_token_id=0;eos_token_id=2
    def decode(self,ids,**kwargs):return ' '.join(map(str,ids))

class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(1)
        self.model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,head_dim=16,max_position_embeddings=256,attention_dropout=0,eos_token_id=2,pad_token_id=0)).eval()
        self.device=torch.device('cpu')
    def test_only_response_likelihood(self):
        a=[3,4,5];b=[6,7,2]
        actual=token_logprobs(self.model,a,b,self.device)
        logits=self.model(torch.tensor([a+b[:-1]])).logits[0,len(a)-1:]
        expected=logits.log_softmax(-1).gather(-1,torch.tensor(b)[:,None])[:,0]
        torch.testing.assert_close(actual,expected)
        self.assertEqual(actual.numel(),len(b))
    def test_sampler_records_actual_behavior(self):
        # Qwen's saved .6/.95 defaults must not silently replace the behavior policy.
        self.model.generation_config.temperature=.6
        self.model.generation_config.top_p=.95
        self.model.generation_config.transformers_version='4.51.0'
        sample=HFSampler(self.model,Tokenizer(),self.device,8).generate([3,4,5],8)
        actual=token_logprobs(self.model,sample['prompt_ids'],sample['response_ids'],self.device)
        torch.testing.assert_close(actual,torch.tensor(sample['old_logprobs']),atol=1e-5,rtol=1e-5)
    def test_group_advantages_and_zero_variance(self):
        adv=grpo_advantages([0.,1.,.3,.3],['a','a','b','b'])
        self.assertLess(adv[0],0);self.assertGreater(adv[1],0);self.assertEqual(adv[2:],[0.,0.])
    def test_window_weighting_and_gradient(self):
        new=torch.tensor([-2.,-3.,-4.],requires_grad=True);old=new.detach().clone();ref=old.clone()
        full,_=window_objective(new,old,ref,1.,3,.5)
        left,_=window_objective(new[:1],old[:1],ref[:1],1.,3,.5)
        right,_=window_objective(new[1:],old[1:],ref[1:],1.,3,.5)
        torch.testing.assert_close(full,left+right)
        full.backward();self.assertGreater(new.grad.abs().sum().item(),0);self.assertIsNone(ref.grad)
    def test_kl_positive_when_policy_changes(self):
        x=torch.tensor([-1.],requires_grad=True)
        loss,metrics=window_objective(x,x.detach(),torch.tensor([-2.]),0.,1,1.,kl_coef=.1)
        self.assertGreater(metrics['kl'],0);loss.backward();self.assertNotEqual(x.grad.item(),0)
    def test_shuffled_resume_and_rank_partition(self):
        first=sft_indices(16,0,2,0,4,42);second=sft_indices(16,0,2,1,4,42)
        self.assertFalse(set(first)&set(second));self.assertEqual(first,sft_indices(16,0,2,0,4,42))
    def test_nonzero_advantages_update_actor_not_reference(self):
        reference=copy.deepcopy(self.model).eval().requires_grad_(False)
        before={k:v.detach().clone() for k,v in self.model.named_parameters()}
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=1e-3,weight_decay=0)
        advantages=grpo_advantages([0.,1.],['same','same'])
        for response,adv in zip([[6,7,2],[8,9,2]],advantages):
            current=token_logprobs(self.model,[3,4,5],response,self.device)
            with torch.no_grad():ref=token_logprobs(reference,[3,4,5],response,self.device)
            loss,_=window_objective(current,current.detach(),ref,adv,len(response),.5)
            loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(p,before[k]) for k,p in self.model.named_parameters()))
        self.assertTrue(all(torch.equal(p,before[k]) and p.grad is None for k,p in reference.named_parameters()))

    def test_retention_ratio(self):
        kinds=[task_for_group(step,rank,0,4,1,[1,2],[3,4],.25,42)[0] for step in range(10) for rank in range(4)]
        self.assertEqual(kinds.count('retention'),10)

class RewardProtocolTests(unittest.TestCase):
    def test_exact_partial_and_invalid_call_rewards(self):
        reward=load_single_reward()
        tool={'name':'read_item','parameters':{'type':'object','properties':{'id':{'type':'integer'}},'required':['id']}}
        target={'version':1,'action':'call','argument_policy':'strict_reference_with_valid_optional_defaults','calls':[{'name':'read_item','arguments':{'id':1}}]}
        gt=json.dumps(target);extra={'tools_json':json.dumps([tool])}
        exact=format_call(target['calls'][0]);partial=format_call({'name':'read_item','arguments':{'id':2}})
        self.assertEqual(reward('tool_single_v3',exact,gt,extra)['score'],1.)
        self.assertEqual(reward('tool_single_v3',partial,gt,extra)['score'],.3)
        bad=exact.replace('<tool_call>\n','<tool_call>').replace('\n</tool_call>','</tool_call>')
        self.assertEqual(reward('tool_single_v3',bad,gt,extra)['score'],0.)
        target.update(action='no_call',calls=[])
        self.assertEqual(reward('tool_single_v3',bad,json.dumps(target),extra)['score'],0.)
        self.assertEqual(reward('tool_single_v3','Please provide the ID.',json.dumps(target),extra)['score'],1.)

class EpisodeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
        cls.scenarios=[json.loads(l) for l in (Path(__file__).resolve().parents[2] / "rl_data/tool_multiturn_v1_bfcl_v2/scenarios/dev.jsonl").open()]
    def replay(self,mode):
        from runtime import oracle
        scenario=next(s for s in self.scenarios if s['mode']==mode)
        expected=oracle(scenario,self.tok);tok=self.tok
        class Replay:
            def __init__(self):self.i=0
            def generate(self,prompt_ids,limit,greedy):
                decision=expected.decisions[self.i];self.i+=1
                assert prompt_ids==tok.encode(render(tok,decision['prompt_messages']),add_special_tokens=False)
                response=tok.encode(decision['response']+tok.eos_token,add_special_tokens=False)
                return dict(prompt_ids=prompt_ids,response_ids=response,old_logprobs=[0.]*len(response),text=decision['response'])
        replay=Replay();actual=collect_episode(scenario,tok,replay)
        self.assertTrue(actual['success']);self.assertEqual(actual['reward'],1.)
        self.assertEqual(len(actual['windows']),len(expected.decisions))
        return expected,actual
    def test_dynamic_tool_restoration_exact_context(self):
        expected,actual=self.replay('tool_restore')
        self.assertNotEqual(expected.decisions[0]['prompt_messages'][0],expected.decisions[1]['prompt_messages'][0])
        self.assertTrue(any(t['kind']=='resume' for t in actual['trace']))
    def test_long_observations_retrieved(self):
        _,actual=self.replay('long_context')
        self.assertTrue(actual['archives'])
        self.assertTrue(any(t['kind']=='tool' and t['call']['name']=='context_read' for t in actual['trace']))

if __name__=='__main__':unittest.main()
