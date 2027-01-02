"""V5-5400 LoRA, using the measured A loop and supervised-token normalization."""
from pathlib import Path
import sys,os,json,time,datetime,math,hashlib,traceback,collections
RUN=Path(sys.argv[1]);C=json.loads((RUN/'config.json').read_text())
os.environ.update(CUDA_VISIBLE_DEVICES=C['gpu_uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
START=time.time();STATE={'pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
def write(name,x):
 p=RUN/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def status(**kw):
 STATE.update(kw,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.time()-START);write('runtime_state.json',STATE)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import torch
 from transformers import AutoModelForCausalLM,set_seed,get_cosine_schedule_with_warmup
 from peft import LoraConfig,get_peft_model
 assert C['micro_batch_size']==1 and C['gradient_accumulation_steps']==32 and C['epochs']==1
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
 torch.set_num_threads(8);set_seed(C['seed']);torch.cuda.set_per_process_memory_fraction(C['gpu_memory_fraction'],0)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 plan=json.loads((RUN/'sampling_plan.json').read_text());assert sha(RUN/'samples.pt')==plan['cache_sha256']
 samples=torch.load(RUN/'samples.pt',weights_only=True,map_location='cpu');indices=samples['indices'];cache=samples['cache']
 assert len(indices)==C['draws_per_epoch'] and math.ceil(len(indices)/32)==C['expected_optimizer_steps']
 status(status='loading_model',global_step=0,total_steps=C['expected_optimizer_steps'])
 model=AutoModelForCausalLM.from_pretrained(C['base_model'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa');model.config.use_cache=False
 model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=C['rank'],lora_alpha=C['lora_alpha'],lora_dropout=C['lora_dropout'],target_modules=C['target_modules'],bias='none'))
 params=[p for p in model.parameters() if p.requires_grad]
 assert sum(p.numel() for p in params)==17432576
 assert all('lora_' in n and p.dtype==torch.float32 for n,p in model.named_parameters() if p.requires_grad)
 assert all(p.dtype==torch.bfloat16 for p in model.parameters() if not p.requires_grad)
 assert all(torch.count_nonzero(p).item()==0 for n,p in model.named_parameters() if 'lora_B' in n)
 model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train();model.to('cuda')
 opt=torch.optim.AdamW(params,lr=C['learning_rate'],weight_decay=C['weight_decay'],foreach=False)
 scheduler=get_cosine_schedule_with_warmup(opt,math.ceil(C['warmup_ratio']*C['expected_optimizer_steps']),C['expected_optimizer_steps'])
 write('resolved_config.json',{**C,'fresh_adapter_verified':True,'trainable_parameters':sum(p.numel() for p in params),'optimizer':'AdamW foreach=False','warmup_steps':math.ceil(C['warmup_ratio']*C['expected_optimizer_steps']),'checkpoint_selection_uses_loss':False})
 torch.cuda.reset_peak_memory_stats();times=[];actual_ids=[];buckets=collections.Counter();input_total=target_total=0;checkpoints=[]
 for step,offset in enumerate(range(0,len(indices),32),start=1):
  batch_indices=indices[offset:offset+32];target_count=sum(cache[i]['target_tokens'] for i in batch_indices)
  opt.zero_grad(set_to_none=True);torch.cuda.synchronize();t0=time.monotonic();loss_sum=0.;lr=opt.param_groups[0]['lr']
  for i in batch_indices:
   row=cache[i];batch={'input_ids':torch.tensor([row['input_ids']],device='cuda'),'attention_mask':torch.ones((1,len(row['input_ids'])),dtype=torch.long,device='cuda'),'labels':torch.tensor([row['labels']],device='cuda')}
   with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss*(row['target_tokens']/target_count)
   assert torch.isfinite(loss),'Nonfinite loss';loss_sum+=float(loss.detach());loss.backward();del batch,loss
   actual_ids.append(row['id']);buckets[row['bucket']]+=1;input_total+=len(row['input_ids']);target_total+=row['target_tokens']
  norm=torch.nn.utils.clip_grad_norm_(params,C['max_grad_norm']);assert torch.isfinite(norm),'Nonfinite gradient'
  opt.step();scheduler.step();torch.cuda.synchronize();seconds=time.monotonic()-t0;times.append(seconds)
  record={'step':step,'seconds':seconds,'loss':loss_sum,'gradient_norm':float(norm),'learning_rate':lr,'examples':len(batch_indices),'input_tokens':sum(len(cache[i]['input_ids']) for i in batch_indices),'supervised_tokens':target_count}
  with (RUN/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  avg=sum(times[-20:])/len(times[-20:]);status(status='training',global_step=step,total_steps=C['expected_optimizer_steps'],epoch=len(actual_ids)/len(indices),draws_completed=len(actual_ids),input_tokens=input_total,supervised_tokens=target_total,loss=loss_sum,gradient_norm=float(norm),seconds_per_update_last20=avg,training_updates_remaining_seconds=(C['expected_optimizer_steps']-step)*avg,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
  if step in C['checkpoint_steps']:
   status(status='saving_checkpoint');dest=RUN/'checkpoints'/f'checkpoint-{step}';dest.mkdir(parents=True,exist_ok=False)
   model.save_pretrained(dest,safe_serialization=True)
   torch.save({'global_step':step,'sample_offset':len(actual_ids),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state(),'sampling_plan_sha256':sha(RUN/'sampling_plan.json')},dest/'training_state.pt')
   (dest/'trainer_state.json').write_text(json.dumps({'global_step':step,'epoch':len(actual_ids)/len(indices),'config':C},indent=2));checkpoints.append(str(dest));status(status='training',last_checkpoint=str(dest))
  if step%5==0 or step==1:print(json.dumps(record),flush=True)
 assert hashlib.sha256(json.dumps(actual_ids,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==plan['ordered_id_sha256']
 assert input_total==plan['input_tokens'] and target_total==plan['supervised_tokens'] and len(actual_ids)==plan['draws']
 write('checkpoint_manifest.json',{Path(p).name:{f.name:sha(f) for f in Path(p).iterdir() if f.is_file()} for p in checkpoints})
 report={'status':'training_completed_awaiting_behavioral_selection','global_step':step,'sampled_draws':len(actual_ids),'unique_decisions_seen':len(set(actual_ids)),'actual_bucket_counts':dict(buckets),'sampling_plan_match':True,'input_tokens':input_total,'supervised_tokens':target_total,'checkpoints':checkpoints,'training_updates_seconds':sum(times),'elapsed_seconds':time.time()-START,'all_losses_and_gradients_finite':True,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'test_used':False}
 write('training_report.json',report);status(**report)
if __name__=='__main__':
 try:main()
 except BaseException as e:status(status='failed',error=repr(e));traceback.print_exc();raise
