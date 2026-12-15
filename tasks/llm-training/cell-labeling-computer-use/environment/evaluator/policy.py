"""Public model input and action contract; no training method."""
import json,re,math
from pathlib import Path
from cellabel import parse_action, format_action
CONTRACT=json.loads(Path(__file__).with_name('contract.json').read_text())
DEFAULT_SYSTEM=('Label every visible cell in the microscopy image. Colored outlines are committed labels; '
 'the cyan trace is the current draft, with a white first point and a ring on its last point. '
 'Use screen pixel coordinates. Reply with exactly one command: click X Y | close | new_cell | '
 'zoom Z [X Y] | zoom_in | zoom_out | pan DX DY | undo | done. '
 'Close each boundary before starting a new cell. Disconnected visible parts of one cell share a cell id. '
 'Explore using zoom and pan. Finish with done after labeling all cells.')

def read_policy(root):
    p=Path(root)/'policy.json'
    if p.is_symlink() or not p.is_file() or p.stat().st_size>CONTRACT['max_policy_bytes']:
        raise ValueError('policy.json must be a regular JSON file within max_policy_bytes')
    d=json.loads(p.read_text())
    keys={'version','system_prompt','history','history_images','memory','context_tokens','max_new_tokens'}
    if not isinstance(d,dict) or set(d)!=keys or type(d['version']) is not int or d['version']!=2:
        raise ValueError('expected policy version 2 with exactly '+', '.join(sorted(keys)))
    if d['history'] is not None and (type(d['history']) is not int or d['history']<0):
        raise ValueError('history must be null (all that fits) or a nonnegative integer')
    if type(d['history_images']) is not bool or type(d['memory']) is not bool:
        raise ValueError('history_images and memory must be booleans')
    for key,limit in [('context_tokens',CONTRACT['context_tokens']),('max_new_tokens',CONTRACT['max_new_tokens'])]:
        if type(d[key]) is not int or not 1<=d[key]<=limit:raise ValueError(key+' outside contract')
    if d['max_new_tokens']>=d['context_tokens']:raise ValueError('context must leave room for input')
    if not isinstance(d['system_prompt'],str) or '<|' in d['system_prompt'] or '|>' in d['system_prompt']:
        raise ValueError('system_prompt must be text without chat control markers')
    d['system_prompt'].encode('utf-8')  # Reject escaped lone surrogates in JSON.
    return d

def messages(policy,history,memory=''):
    result=[{'role':'system','content':[{'type':'text','text':policy['system_prompt']}]}]
    for turn in history:
        if policy['history_images']:
            result.append({'role':'user','content':[{'type':'image'},{'type':'text','text':'Next command:'}]})
        else:
            result.append({'role':'user','content':[{'type':'text','text':'Previous step:'}]})
        result.append({'role':'assistant','content':[{'type':'text','text':turn['action']}]})
    text='Next command: Reply with one command or JSON with an action string and optional reasoning string.'
    if policy['memory']:
        text='Memory: '+memory+'\nReply as JSON with action and memory string fields, and an optional reasoning string. '+text
    result.append({'role':'user','content':[{'type':'image'},{'type':'text','text':text}]})
    return result

def parse_response(policy,text):
    memory_enabled=policy.get('memory',False)
    if not memory_enabled and not text.lstrip().startswith('{'):return text,None
    try:
        d=json.loads(text)
        required={'action','memory'} if memory_enabled else {'action'}
        if not isinstance(d,dict) or not required<=set(d)<=required|{'reasoning'} or not all(isinstance(x,str) for x in d.values()):
            raise ValueError('invalid memory response')
        for value in d.values():value.encode('utf-8')
        if '<|' in d.get('memory','') or '|>' in d.get('memory',''):raise ValueError('chat control markers in memory')
        return d['action'],d.get('memory')
    except (ValueError,TypeError):return 'INVALID',None

def apply_command(app,text):
    """Strict whole-response parser. Rejected commands are no-ops with visible feedback."""
    text=text.strip()
    try:
        if '\n' in text or not text or len(text)>128:
            raise ValueError('one command required')
        parts=text.split()
        for arg in parts[1:]:
            if not re.fullmatch(r'-?\d+(?:\.\d+)?',arg) or not math.isfinite(float(arg)) or abs(float(arg))>100000:
                raise ValueError('invalid numeric argument')
        action=parse_action(text)
        msg=app.apply(action)
        return format_action(action),bool(msg)
    except (ValueError,OverflowError,KeyError):
        app.message='invalid command'
        return 'INVALID',True
