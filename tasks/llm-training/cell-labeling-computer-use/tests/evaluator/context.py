"""Sliding multimodal context, measured after the pinned processor expands image tokens."""
import base64,io
from PIL import Image
from policy import messages,CONTRACT


def encode_screen(screen):
    buf=io.BytesIO();Image.fromarray(screen).save(buf,format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def decode_screen(value):
    with Image.open(io.BytesIO(base64.b64decode(value))) as image:return image.convert('RGB')


def prepare_context(proc,policy,screen,state):
    """Mutates only retained observations/memory, which the controller checkpoints.

    Keep the newest contiguous suffix of complete turns; never cut image tokens or
    the current screenshot. Optional memory is prefix-truncated only if necessary
    to fit alongside the system prompt and current screenshot. Accounting includes
    actual byte/control text IDs plus 1088 visual features per screenshot.
    """
    limit=policy['context_tokens']-policy['max_new_tokens']
    current=Image.fromarray(screen)
    history=state['turns']
    n=policy['history']
    if n is not None:history=history[-n:] if n else []
    memory=state['memory'] if policy['memory'] else ''
    decoded={}
    def render(turns,note):
        text=proc.apply_chat_template(messages(policy,turns,note),tokenize=False,add_generation_prompt=True)
        images=[]
        if policy['history_images']:
            for turn in turns:
                key=id(turn)
                if key not in decoded:decoded[key]=decode_screen(turn['image'])
                images.append(decoded[key])
        images.append(current)
        inputs=proc(text=[text],images=[images],padding=False,return_tensors='np')
        return text,images,len(inputs['input_ids'][0])+CONTRACT['image_tokens']*len(images)
    minimum=render([], '')
    if minimum[2]>limit:raise ValueError('system prompt + current screenshot + output reserve exceed context_tokens')
    base=render([],memory) if memory else minimum
    if base[2]>limit:
        tokens=proc.tokenizer.encode(memory,add_special_tokens=False)
        lo,hi=0,len(tokens)
        while lo<hi:
            mid=(lo+hi+1)//2
            if render([],proc.tokenizer.decode(tokens[:mid],skip_special_tokens=True))[2]<=limit:lo=mid
            else:hi=mid-1
        memory=proc.tokenizer.decode(tokens[:lo],skip_special_tokens=True)
        base=render([],memory)
    result=render(history,memory) if history else base
    if result[2]>limit:
        lo,hi=0,len(history)
        while lo<hi:
            mid=(lo+hi+1)//2
            if render(history[-mid:],memory)[2]<=limit:lo=mid
            else:hi=mid-1
        history=history[-lo:] if lo else []
        result=render(history,memory) if history else base
    if result[2]>limit:raise ValueError('context fitting failed')
    state['turns']=history;state['memory']=memory
    return result
