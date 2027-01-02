"""Canonical BFCL Qwen-FC call format shared by data generation and RL.
The training gate is deliberately stricter than extraction: malformed or mixed
call blocks must never turn into a rewarded no-call or partially executed action.
"""
import json
import math
import re

VERSION='bfcl_qwen_fc_v2'
CALL_PATTERN=r'<tool_call>\n(.*?)\n</tool_call>'
CALL_INSTRUCTION='For each tool call output exactly:\n<tool_call>\n{"name":"tool_name","arguments":{}}\n</tool_call>\nKeep the newline after <tool_call> and before </tool_call>. Separate multiple calls with a newline. Otherwise respond to the user normally.'

def format_call(call):
    if not isinstance(call,dict) or set(call)!={'name','arguments'} or not isinstance(call['name'],str) or not isinstance(call['arguments'],dict):
        raise ValueError('Invalid call object')
    return '<tool_call>\n'+json.dumps({'name':call['name'],'arguments':call['arguments']},allow_nan=False)+'\n</tool_call>'

def _pairs(items):
    result={}
    for k,v in items:
        if k in result:raise ValueError('Duplicate JSON key')
        result[k]=v
    return result

def _bad_constant(value):raise ValueError('Nonfinite JSON constant')
def _finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite number')
    if isinstance(value,dict):
        for v in value.values():_finite(v)
    if isinstance(value,list):
        for v in value:_finite(v)

def parse_output(text):
    if not isinstance(text,str) or not text.strip():return 'invalid',None
    final=text.strip()
    if final.startswith('<think>'):
        end=final.find('</think>')
        if end<0 or '<think>' in final[7:end] or 'tool_call' in final[:end].casefold():return 'invalid',None
        final=final[end+8:].strip()
    if not final or any(s in final for s in ('<think>','</think>','<|im_start|>','<|im_end|>')):return 'invalid',None
    if 'tool_call' in final.casefold() or '```' in final:
        matches=list(re.finditer(CALL_PATTERN,final,re.S));pos=0;calls=[]
        if not matches:return 'invalid',None
        try:
            for match in matches:
                if final[pos:match.start()].strip():return 'invalid',None
                call=json.loads(match.group(1),object_pairs_hook=_pairs,parse_constant=_bad_constant);_finite(call)
                if not isinstance(call,dict) or set(call)!={'name','arguments'} or not isinstance(call['name'],str) or not isinstance(call['arguments'],dict):return 'invalid',None
                calls.append(call);pos=match.end()
            if final[pos:].strip():return 'invalid',None
        except (ValueError,TypeError,RecursionError):return 'invalid',None
        return 'call',calls
    if final.startswith(('{','[')) or re.match(r'^[A-Za-z_][\w.]*\s*\(',final):return 'invalid',None
    return 'text',final

def validate_target(text):
    kind,value=parse_output(text)
    if kind=='invalid':raise ValueError('SFT target violates BFCL Qwen-FC output protocol')
    return kind,value
