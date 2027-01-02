import os,sys,pathlib,json,time,math,datetime,traceback,subprocess,hashlib,collections
RUN=pathlib.Path(sys.argv[1]).resolve()
C=json.loads((RUN/'config.json').read_text())
os.environ['CUDA_VISIBLE_DEVICES']=C['gpu_uuid']
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
os.environ['PYTHONNOUSERSITE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['WANDB_DISABLED']='true'
START=time.time()
STATUS={'status':'initializing','run_id':C['run_id'],'pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
def write_json(name,obj):
 p=RUN/name;tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(p)
def status(**updates):
 STATUS.update(updates);STATUS['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 STATUS['elapsed_seconds']=time.time()-START;write_json('runtime_state.json',STATUS)
status()
try:
 import torch
 from transformers import AutoModelForCausalLM,AutoTokenizer,TrainingArguments,Trainer,TrainerCallback,set_seed
 from peft import LoraConfig,get_peft_model,TaskType
 torch.set_num_threads(8);set_seed(C['seed'])
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 torch.cuda.set_per_process_memory_fraction(C['gpu_allocator_memory_fraction'],0)
 assert torch.cuda.is_bf16_supported()
 sys.path.insert(0,C['dataset_dir'])
 from training_data import DecisionDataset,CompletionOnlyCollator
 train_data=DecisionDataset(pathlib.Path(C['dataset_dir'])/'data/train.steps.jsonl')
 val_data=DecisionDataset(pathlib.Path(C['dataset_dir'])/'data/validation.steps.jsonl')
 test_data=DecisionDataset(pathlib.Path(C['dataset_dir'])/'data/test.steps.jsonl')
 tok=AutoTokenizer.from_pretrained(C['base_model'],local_files_only=True)
 collator=CompletionOnlyCollator(tok,max_length=C['max_length'])
 # Confirm real loss boundaries with examples from each task category before any optimization.
 examples={}
 for i in range(len(train_data)):
  r=train_data[i];examples.setdefault(r['kind'],r)
  if len(examples)==5:break
 for r in examples.values():
  b=collator([r]);n=r['prompt_tokens'];t=r['total_tokens']
  assert (b['labels'][0,:n]==-100).all()
  assert int((b['labels']!=-100).sum())==t-n
 model=AutoModelForCausalLM.from_pretrained(C['base_model'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation=C['attention'])
 model.config.use_cache=False
 lc=LoraConfig(task_type=TaskType.CAUSAL_LM,r=C['rank'],lora_alpha=C['lora_alpha'],lora_dropout=C['lora_dropout'],target_modules=C['target_modules'],bias='none')
 model=get_peft_model(model,lc)
 trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
 ntrain=sum(p.numel() for _,p in trainable)
 assert ntrain==17432576
 assert all('lora_' in n and p.dtype==torch.float32 for n,p in trainable)
 assert all(p.dtype==torch.bfloat16 for n,p in model.named_parameters() if not p.requires_grad)
 model.to('cuda')
 model.print_trainable_parameters()
 class CheckedTrainer(Trainer):
  train_examples_seen=0
  train_supervised_tokens_seen=0
  train_input_tokens_seen=0
  def training_step(self,model,inputs,num_items_in_batch=None):
   result=super().training_step(model,inputs,num_items_in_batch)
   if not torch.isfinite(result).all():raise RuntimeError('Non-finite training loss')
   self.train_examples_seen+=int(inputs['input_ids'].shape[0])
   self.train_supervised_tokens_seen+=int((inputs['labels']!=-100).sum().item())
   self.train_input_tokens_seen+=int(inputs['attention_mask'].sum().item())
   return result
 class Monitor(TrainerCallback):
  def __init__(self):self.times=[];self.t0=None;self.eval_seconds=None
  def on_train_begin(self,args,state,control,**kwargs):
   assert state.max_steps==C['expected_optimizer_steps'],state.max_steps
   torch.cuda.reset_peak_memory_stats();status(status='training',global_step=0,total_steps=state.max_steps)
  def on_step_begin(self,args,state,control,**kwargs):self.t0=time.perf_counter()
  def on_step_end(self,args,state,control,**kwargs):
   if self.t0 is not None:self.times.append(time.perf_counter()-self.t0)
   window=self.times[-20:];mean=sum(window)/len(window)
   remaining=(state.max_steps-state.global_step)*mean
   if self.eval_seconds:
    # Remaining periodic validation, final validation, and one held-out evaluation.
    evals=max(0,(state.max_steps-1)//C['eval_save_steps']-state.global_step//C['eval_save_steps'])+2
    remaining+=evals*self.eval_seconds
   if state.global_step%5==0 or state.global_step==1 or state.global_step==state.max_steps:
    status(status='training',global_step=state.global_step,total_steps=state.max_steps,epoch=state.epoch,train_examples_seen=trainer.train_examples_seen,train_supervised_tokens_seen=trainer.train_supervised_tokens_seen,train_input_tokens_seen=trainer.train_input_tokens_seen,seconds_per_update_last20=mean,estimated_remaining_seconds=remaining,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,best_validation_loss=state.best_metric,best_checkpoint=state.best_model_checkpoint)
   if state.global_step==state.max_steps:
    control.should_evaluate=True;control.should_save=True;control.should_log=True
   return control
  def on_log(self,args,state,control,logs=None,**kwargs):
   logs=logs or {}
   for name in ['loss','grad_norm']:
    if name in logs and not math.isfinite(float(logs[name])):raise RuntimeError('Non-finite '+name)
   entry={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'step':state.global_step,**logs}
   with (RUN/'metrics.jsonl').open('a') as f:f.write(json.dumps(entry,default=str)+'\n')
   print('METRICS',json.dumps(entry,default=str),flush=True)
  def on_evaluate(self,args,state,control,metrics=None,**kwargs):
   metrics=metrics or {}
   if 'eval_runtime' in metrics:self.eval_seconds=metrics['eval_runtime']
   status(last_evaluation=metrics,global_step=state.global_step,best_validation_loss=state.best_metric,best_checkpoint=state.best_model_checkpoint)
  def on_save(self,args,state,control,**kwargs):
   status(last_saved_checkpoint=str(RUN/'checkpoints'/f'checkpoint-{state.global_step}'),best_validation_loss=state.best_metric,best_checkpoint=state.best_model_checkpoint)
 monitor=Monitor()
 args=TrainingArguments(output_dir=str(RUN/'checkpoints'),num_train_epochs=C['epochs'],per_device_train_batch_size=C['micro_batch_size'],per_device_eval_batch_size=C['eval_batch_size'],gradient_accumulation_steps=C['gradient_accumulation_steps'],learning_rate=C['learning_rate'],lr_scheduler_type=C['lr_scheduler'],warmup_ratio=C['warmup_ratio'],weight_decay=C['weight_decay'],max_grad_norm=C['max_grad_norm'],bf16=True,tf32=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},eval_strategy='steps',eval_steps=C['eval_save_steps'],save_strategy='steps',save_steps=C['eval_save_steps'],save_total_limit=C['save_total_limit'],save_only_model=False,load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,logging_steps=5,logging_first_step=True,logging_nan_inf_filter=False,report_to=[],disable_tqdm=True,remove_unused_columns=False,prediction_loss_only=True,dataloader_num_workers=2,dataloader_pin_memory=True,dataloader_drop_last=False,seed=C['seed'],data_seed=C['seed'],save_safetensors=True)
 optimizer=torch.optim.AdamW([p for _,p in trainable],lr=C['learning_rate'],betas=(0.9,0.999),eps=1e-8,weight_decay=C['weight_decay'],foreach=False)
 trainer=CheckedTrainer(model=model,args=args,train_dataset=train_data,eval_dataset=val_data,data_collator=collator,processing_class=tok,optimizers=(optimizer,None),callbacks=[monitor])
 resolved={'trainable_parameters':ntrain,'all_trainable_are_lora_fp32':True,'base_parameters_frozen_bf16':True,'model_accepts_loss_kwargs':trainer.model_accepts_loss_kwargs,'training_arguments':args.to_dict(),'lora_config':json.loads(lc.to_json_string()) if hasattr(lc,'to_json_string') else str(lc)}
 write_json('resolved_config.json',resolved)
 print('RESOLVED_CONFIG',json.dumps(resolved,default=str),flush=True)
 status(status='baseline_validation')
 baseline=trainer.evaluate(metric_key_prefix='baseline_validation')
 write_json('baseline_validation.json',baseline)
 monitor.eval_seconds=baseline.get('baseline_validation_runtime')
 status(baseline_validation=baseline,status='starting_training')
 result=trainer.train()
 assert trainer.state.global_step==472
 assert trainer.train_examples_seen==15100
 assert trainer.train_supervised_tokens_seen==760010
 assert trainer.train_input_tokens_seen==19778217
 status(status='saving_best_adapter',global_step=trainer.state.global_step,train_examples_seen=trainer.train_examples_seen)
 trainer.save_model(str(RUN/'best_adapter'))
 trainer.state.save_to_json(str(RUN/'trainer_state.json'))
 write_json('train_metrics.json',result.metrics)
 status(status='heldout_evaluation')
 heldout=trainer.evaluate(eval_dataset=test_data,metric_key_prefix='heldout')
 write_json('heldout_metrics.json',heldout)
 hashes={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (RUN/'best_adapter').iterdir() if p.is_file()}
 write_json('best_adapter_sha256.json',hashes)
 final={'status':'completed','global_step':trainer.state.global_step,'epoch':trainer.state.epoch,'train_examples_seen':trainer.train_examples_seen,'train_supervised_tokens_seen':trainer.train_supervised_tokens_seen,'train_input_tokens_seen':trainer.train_input_tokens_seen,'baseline_validation':baseline,'best_validation_loss':trainer.state.best_metric,'best_checkpoint':trainer.state.best_model_checkpoint,'best_adapter':str(RUN/'best_adapter'),'train_metrics':result.metrics,'heldout_metrics':heldout,'elapsed_seconds':time.time()-START,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'bfcl_evaluated':False,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 write_json('final_report.json',final);status(**final);print('TRAINING_COMPLETE',json.dumps(final,indent=2),flush=True)
except Exception as exc:
 status(status='failed',error=repr(exc));traceback.print_exc();sys.exit(1)
