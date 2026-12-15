"""Fixed tiny visual encoder + autoregressive cross-attention decoder; no training recipe."""
import json,math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

VOCAB=264
WIDTH=128
IMAGE_TOKENS=34*32
PAD,BOS,EOS,SYSTEM,USER,ASSISTANT,IMAGE,END=range(8)

class ByteTokenizer:
    pad_token_id=PAD
    eos_token_id=EOS
    def encode(self,text,**kwargs):return [b+8 for b in text.encode('utf-8')]
    def decode(self,tokens,**kwargs):return bytes(int(t)-8 for t in tokens if 8<=int(t)<VOCAB).decode('utf-8',errors='replace')

class TinyProcessor:
    tokenizer=ByteTokenizer()
    def apply_chat_template(self,messages,**kwargs):
        # A structured serialization avoids treating text as control tokens.
        return json.dumps(messages,separators=(',',':'),ensure_ascii=False)
    def __call__(self,text,images,**kwargs):
        batches=[]
        for prompt in text:
            ids=[BOS]
            for message in json.loads(prompt):
                ids.append({'system':SYSTEM,'user':USER,'assistant':ASSISTANT}[message['role']])
                for item in message['content']:
                    ids.extend([IMAGE] if item['type']=='image' else self.tokenizer.encode(item['text']))
                ids.append(END)
            ids.append(ASSISTANT);batches.append(ids)
        return {'input_ids':batches}
    def pixels(self,images,device,dtype):
        if any(im.size!=(512,540) for im in images):raise ValueError('expected full 512x540 RGB screenshots')
        a=np.stack([np.asarray(im.convert('RGB'),dtype=np.float32)/127.5-1 for im in images])
        return torch.from_numpy(a).permute(0,3,1,2).to(device=device,dtype=dtype)

def positions(length,width,device):
    index=torch.arange(length,device=device,dtype=torch.float32)[:,None]
    freq=torch.exp(torch.arange(0,width,2,device=device,dtype=torch.float32)*(-math.log(10000.)/width))
    result=torch.empty(length,width,device=device)
    result[:,0::2]=torch.sin(index*freq);result[:,1::2]=torch.cos(index*freq)
    return result

class TinyVLM(nn.Module):
    """827,272 parameters, including encoder, embeddings, decoder, norms and output bias.

    Training API: encode_images(N,3,540,512) -> memory(1,N*1088,128).
    forward(token_ids[B,T], memory[B,S,128]) -> logits[B,T,264].
    Agents implement their own batching, loss, data generation and optimizer.
    """
    def __init__(self):
        super().__init__()
        blocks=[]
        for source,target in [(3,16),(16,32),(32,64),(64,128)]:
            blocks.extend([nn.Conv2d(source,target,3,stride=2,padding=1),nn.GroupNorm(4,target),nn.GELU()])
        self.vision=nn.Sequential(*blocks)
        self.embedding=nn.Embedding(VOCAB,WIDTH)
        self.layers=nn.ModuleList([nn.TransformerDecoderLayer(WIDTH,4,384,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(3)])
        self.norm=nn.LayerNorm(WIDTH)
        self.output_bias=nn.Parameter(torch.zeros(VOCAB))
    def encode_images(self,images):
        f=self.vision(images);n,c,h,w=f.shape
        if (h,w)!=(34,32):raise ValueError('wrong visual grid')
        y=positions(h,c//2,f.device)[:,None,:].expand(h,w,c//2)
        x=positions(w,c//2,f.device)[None,:,:].expand(h,w,c//2)
        spatial=torch.cat([y,x],dim=-1).reshape(1,h*w,c)
        frames=positions(n,c,f.device)[:,None,:]
        return (f.flatten(2).transpose(1,2)+(spatial+frames).to(f.dtype)).reshape(1,n*h*w,c)
    def forward(self,token_ids,memory):
        t=token_ids.shape[1]
        x=self.embedding(token_ids)+positions(t,WIDTH,token_ids.device).to(memory.dtype)[None]
        mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        for layer in self.layers:x=layer(x,memory,tgt_mask=mask)
        return F.linear(self.norm(x),self.embedding.weight,self.output_bias)
    @torch.inference_mode()
    def generate(self,token_ids,memory,max_new_tokens):
        generated=[]
        for _ in range(max_new_tokens):
            logits=self(token_ids,memory)[:,-1].clone()
            eos_logits=logits[:,EOS].clone()
            logits[:,:8]=-torch.inf
            # EOS is allowed; role/control tokens cannot be emitted as action text.
            logits[:,EOS]=eos_logits
            next_id=logits.argmax(-1)
            value=int(next_id.item())
            if value==EOS:break
            generated.append(value)
            token_ids=torch.cat([token_ids,next_id[:,None]],dim=1)
        return ByteTokenizer().decode(generated)
