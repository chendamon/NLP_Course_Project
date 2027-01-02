"""Lossless external observation/history storage and bounded model requests."""
import copy
import hashlib
import json


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


class ContextBudgetError(ValueError):
    pass


class Archive:
    def __init__(self):
        self.data = {}

    def put(self, value):
        ref = hashlib.sha256(dumps(value).encode()).hexdigest()[:20]
        self.data[ref] = copy.deepcopy(value)
        return ref

    def read(self, ref, path='', offset=0, limit=8, char_limit=1024):
        if ref not in self.data:
            return {'error': 'unknown_archive_reference'}
        if not isinstance(offset, int) or not isinstance(limit, int) or not 1 <= limit <= 16 or not isinstance(char_limit,int) or not 1<=char_limit<=2048:
            return {'error': 'invalid_page', 'limit_range': [1, 16]}
        value = self.data[ref]
        try:
            for component in path.split('.') if path else []:
                value = value[int(component)] if isinstance(value, list) else value[component]
        except (KeyError, IndexError, ValueError, TypeError):
            return {'error': 'unknown_path'}
        if isinstance(value, (list, str)):
            start = max(0, len(value) + offset) if offset < 0 else offset
            page = value[start:start+(char_limit if isinstance(value,str) else limit)]
            return {'ref': ref, 'path': path, 'offset': start, 'total': len(value), 'items': page,
                    'next_offset': start+len(page) if start+len(page) < len(value) else None}
        return {'ref': ref, 'path': path, 'value': value}

    def preview(self, value):
        ref = self.put(value)
        if isinstance(value, dict):
            summary = {k: (v if not isinstance(v, (dict, list)) and len(str(v)) < 160
                           else {'type': type(v).__name__, 'length': len(v)}) for k, v in value.items()}
        else:
            summary = {'type': type(value).__name__, 'length': len(value)}
        return {'archived': True, 'ref': ref, 'summary': summary,
                'instruction': 'Use context_read(ref,path,offset,limit) to retrieve exact data. Negative offsets count from the end. Nothing was discarded.'}


CONTEXT_TOOL = {'name': 'context_read', 'description': 'Read exact archived observations or earlier conversation messages. Dot paths select object keys/list indices; offset and limit paginate arrays; for strings offset is a character index and char_limit (default1024, maximum2048) controls page length. Negative offsets count from the end. Large results may be archived again; use a more specific path.',
                'parameters': {'type': 'object', 'properties': {'ref': {'type': 'string'}, 'path': {'type': 'string'},
                 'offset': {'type': 'integer'}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 16}, 'char_limit': {'type':'integer','minimum':1,'maximum':2048}},
                 'required': ['ref'], 'additionalProperties': False}}


class ContextManager:
    def __init__(self, tokenizer, archive, input_budget=12288, output_budget=2048, model_limit=40960):
        if input_budget+output_budget+64 > model_limit:
            raise ContextBudgetError('input + output + margin exceeds model capacity')
        self.tokenizer, self.archive = tokenizer, archive
        self.input_budget, self.output_budget = input_budget, output_budget
        self.model_limit = model_limit
        self.compactions = 0

    def render(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    def count(self, messages):
        return len(self.tokenizer.encode(self.render(messages), add_special_tokens=False))

    def observation(self, value):
        text = dumps(value)
        if len(text) > 6000 or len(self.tokenizer.encode(text, add_special_tokens=False)) > 1800:
            return dumps(self.archive.preview(value))
        return text

    def fit(self, messages):
        result = copy.deepcopy(messages)
        if self.count(result) <= self.input_budget:
            return result
        # Keep the system, the latest user request and its entire active tool exchange.
        # Archive whole completed turns rather than orphaning assistant/tool messages.
        user_indices = [i for i, m in enumerate(result) if m['role'] == 'user' and not m.get('_context_notice')]
        latest = user_indices[-1] if user_indices else 1
        if latest > 1:
            old = result[1:latest]
            ref = self.archive.put(old)
            notice = {'role': 'user', '_context_notice':True, 'content': dumps({'conversation_archive': ref,
                       'messages': len(old), 'instruction': 'Earlier user requests and tool results are available through context_read. Retrieve them if the current request refers to earlier details.'})}
            result = [result[0], notice] + result[latest:]
            self.compactions += 1
        if self.count(result) > self.input_budget:
            # For an unusually long active turn retain the latest complete assistant/tool
            # exchange; archive the intervening messages, with exact retrieval available.
            latest = max(i for i,m in enumerate(result) if m['role']=='user' and not m.get('_context_notice'))
            assistants = [i for i in range(latest+1,len(result)) if result[i]['role']=='assistant']
            if len(assistants) >= 2:
                cut = assistants[-1]
                ref = self.archive.put(result[latest+1:cut])
                note = {'role':'user','_context_notice':True,'content':dumps({'active_turn_archive':ref,'instruction':'Previous steps of this active request are archived; context_read retrieves exact messages. The original request immediately precedes this notice.'})}
                result = result[:latest+1]+[note]+result[cut:]
                self.compactions += 1
        n = self.count(result)
        if n > self.input_budget:
            raise ContextBudgetError(f'Uncompressible system/current request: {n} tokens, budget {self.input_budget}; no request sent')
        return result
