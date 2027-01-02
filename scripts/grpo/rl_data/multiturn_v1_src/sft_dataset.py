"""verl FSDP SFT adapter: exact rendered context, next assistant tokens only."""
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from protocol import validate_target


def plain(value):
    if hasattr(value,'tolist'):return plain(value.tolist())
    if isinstance(value,list):return [plain(x) for x in value]
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    return value


class DecisionSFTDataset(Dataset):
    def __init__(self,parquet_files,tokenizer,config=None):
        self.tokenizer=tokenizer;self.config=config or {};self.max_length=self.config.get('max_length',14336)
        paths=[parquet_files] if isinstance(parquet_files,str) else list(parquet_files)
        self.rows=[r for path in paths for r in pq.read_table(path).to_pylist()]
        for row in self.rows:validate_target(row['response'])
        repeat=int(self.config.get('retention_repeat',1))
        if repeat<1:raise ValueError('retention_repeat must be >=1')
        self.indices=[i for i,r in enumerate(self.rows) for _ in range(repeat if r['kind']=='retention' and r['split']=='train' else 1)]
        if self.config.get('truncation','error')!='error':raise ValueError('Silent SFT truncation is disabled')

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        row=self.rows[self.indices[index]]
        prompt=self.tokenizer.apply_chat_template(plain(row['prompt_messages']),tokenize=False,add_generation_prompt=True,enable_thinking=True)
        a=self.tokenizer.encode(prompt,add_special_tokens=False)
        b=self.tokenizer.encode(row['response']+self.tokenizer.eos_token,add_special_tokens=False)
        assert len(a)==row['prompt_tokens'],(row['id'],len(a),row['prompt_tokens'])
        n=len(a)+len(b)
        if n>self.max_length:raise ValueError(f'{row["id"]}: {n} > {self.max_length}')
        pad=self.max_length-n
        return {'input_ids':torch.tensor(a+b+[self.tokenizer.pad_token_id]*pad,dtype=torch.long),
                'attention_mask':torch.tensor([1]*n+[0]*pad,dtype=torch.long),
                'position_ids':torch.tensor(list(range(n))+[0]*pad,dtype=torch.long),
                # FSDPSFTTrainer shifts this mask by one with labels. Mark target positions.
                'loss_mask':torch.tensor([0]*len(a)+[1]*len(b)+[0]*pad,dtype=torch.long)}
