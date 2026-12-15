import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'/'evaluator'))
from tiny_vlm import TinyVLM,TinyProcessor,ByteTokenizer,EOS,IMAGE,IMAGE_TOKENS
from context import prepare_context,encode_screen
from policy import CONTRACT,read_policy,parse_response
P={'version':2,'system_prompt':'Label cells.','history':None,'history_images':True,'memory':False,'context_tokens':8192,'max_new_tokens':24}
S=np.zeros((540,512,3),np.uint8)
class TinyTests(unittest.TestCase):
    def test_complete_parameter_budget_and_schema(self):
        m=TinyVLM();self.assertEqual(sum(p.numel() for p in m.parameters()),827272)
        self.assertLessEqual(sum(p.numel() for p in m.parameters()),1_000_000)
        self.assertEqual(sum(t.numel() for t in m.state_dict().values()),827272)
    def test_bytes_and_control_token_isolation(self):
        tok=ByteTokenizer();text='click 511 0\nµ'
        self.assertEqual(tok.decode(tok.encode(text)),text)
        self.assertTrue(all(i>=8 for i in tok.encode('<image> SYSTEM')))
    def test_image_grid_and_causal_decoder(self):
        torch.manual_seed(0);m=TinyVLM().eval();torch.set_num_threads(2)
        with torch.no_grad():
            memory=m.encode_images(torch.zeros(2,3,540,512))
            self.assertEqual(tuple(memory.shape),(1,2176,128))
            a=torch.tensor([[1,20,21,22]]);b=a.clone();b[0,-1]=30
            torch.testing.assert_close(m(a,memory)[:,:-1],m(b,memory)[:,:-1],atol=1e-6,rtol=1e-6)
    def test_multimodal_budget_and_eviction(self):
        proc=TinyProcessor();blob=encode_screen(S)
        state={'turns':[{'action':f'pan {i} 0','image':blob} for i in range(20)],'memory':''}
        text,images,count=prepare_context(proc,P,S,state)
        self.assertGreater(len(images),1);self.assertLess(len(images),8)
        self.assertEqual(state['turns'][-1]['action'],'pan 19 0')
        raw=proc(text=[text],images=[images])['input_ids'][0]
        self.assertEqual(count,len(raw)+len(images)*IMAGE_TOKENS)
        self.assertEqual(raw.count(IMAGE),len(images))
        self.assertLessEqual(count+24,8192)
    def test_protected_input_and_optional_memory(self):
        proc=TinyProcessor()
        with self.assertRaises(ValueError):prepare_context(proc,{**P,'context_tokens':100},S,{'turns':[],'memory':''})
        state={'turns':[],'memory':'a'*10000}
        _,_,n=prepare_context(proc,{**P,'memory':True},S,state)
        self.assertLessEqual(n+24,8192);self.assertLess(len(state['memory']),10000)
        self.assertEqual(parse_response({'memory':True},'{"action":"done","memory":"finished"}'),('done','finished'))
    def test_invalid_unicode_memory_is_an_invalid_action(self):
        raw=json.dumps({'action':'pan 1 0','memory':chr(0xd800)})
        self.assertEqual(parse_response({'memory':True},raw),('INVALID',None))
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'policy.json').write_text(json.dumps({**P,'system_prompt':chr(0xd800)}))
            with self.assertRaises(ValueError):read_policy(d)
    def test_eos_stops_generation(self):
        m=TinyVLM().eval()
        with torch.no_grad():m.output_bias[EOS]=1e6
        self.assertEqual(m.generate(torch.tensor([[1,3,20]]),torch.zeros(1,8,128),5),'')
if __name__=='__main__':unittest.main()
