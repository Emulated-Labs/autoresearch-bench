import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'/'evaluator'))
from cellabel import LabelApp
from policy import CONTRACT,apply_command,messages
from runner import rollout,action_budget,snapshot_app
from metric import score_instances,decode_rle,aggregate

class ContractTests(unittest.TestCase):
    def test_rectangular_coordinate_roundtrip_and_border(self):
        for shape in [(256,1024),(1024,256),(1024,1024)]:
            a=LabelApp(np.zeros(shape,np.uint8),status_h=CONTRACT['status_height'])
            for zoom in [.125,.5,1,2,8]:
                a.set_zoom(zoom);a.pan(10000,-10000)
                self.assertGreaterEqual(a.cx,0);self.assertLessEqual(a.cx,a.W)
                for point in [(0,0),(a.W-1,a.H-1)]:
                    np.testing.assert_allclose(a.to_image(*a.to_screen(*point)),point,atol=1e-9)
    def test_app_interface(self):
        a=LabelApp(np.zeros((1024,768),np.uint8),status_h=CONTRACT['status_height'])
        self.assertEqual(a.screenshot().shape,(540,512,3))
        self.assertEqual(a.zoom,a.fit_zoom())
        self.assertEqual((a.cx,a.cy),(384,512))
        self.assertFalse(hasattr(a,'visited'))
        self.assertFalse(CONTRACT['navigation_memory'])
    def test_budget_is_area_only(self):
        self.assertEqual(action_budget(1024,1024),9000)
        self.assertEqual(action_budget(256,1024),action_budget(1024,256))
        for shape,budget in [((512,256),2000),((512,512),3000),((1024,512),5000)]:
            self.assertEqual(action_budget(*shape),budget)
    def test_overlap_matching(self):
        x=np.arange(10);y=np.arange(5,15)
        self.assertEqual(score_instances([x,y],[x,y])['map'],1.)
        self.assertLess(score_instances([x,x],[x])['map'],1.)
        self.assertEqual(score_instances([],[])['map'],1.)
        self.assertEqual(score_instances([x],[])['map'],0.)
        self.assertEqual(score_instances([np.arange(5)],[np.arange(10)])['thresholds'][0]['tp'],0)
    def test_rle_column_major(self):
        np.testing.assert_array_equal(decode_rle('2 3',3,2),[1,3,4])
        with self.assertRaises(ValueError):decode_rle('6 2',3,2)
    def test_equal_group_weight(self):
        self.assertEqual(aggregate([{'stratum':'a','map':1.}]*3+[{'stratum':'b','map':0.}])['score'],.5)
    def test_resume_exact_and_bound_to_identity(self):
        commands=['click 30 30','click 90 30','click 60 90','close','new_cell','done']
        def predictor(screens,histories):
            return [commands[(commands.index(h['turns'][-1]['action'])+1) if h['turns'] else 0] for h in histories]
        def apps():return [LabelApp(np.zeros((256,384),np.uint8),status_h=CONTRACT['status_height'])]
        with tempfile.TemporaryDirectory() as temp:
            a=apps();r=rollout(a,predictor,'id',Path(temp)/'full')
            b=apps()
            with self.assertRaises(InterruptedError):rollout(b,predictor,'id',Path(temp)/'resume',interrupt_after=3)
            b=apps();rr=rollout(b,predictor,'id',Path(temp)/'resume',resume=True)
            self.assertEqual(r,rr);self.assertEqual(snapshot_app(a[0]),snapshot_app(b[0]))
            self.assertEqual((Path(temp)/'full/actions.jsonl').read_bytes(),(Path(temp)/'resume/actions.jsonl').read_bytes())
            with self.assertRaises(ValueError):rollout(apps(),predictor,'wrong',Path(temp)/'resume',resume=True)
    def test_exhaustion_is_partial_credit_and_slots_stay_fixed(self):
        old=dict(CONTRACT['action_budget']);CONTRACT['action_budget'].update(base=3,per_block=0,round_up_to=1)
        lengths=[]
        def predict(s,h):lengths.append(len(s));return ['done','click 20 20']
        try:
            with tempfile.TemporaryDirectory() as d:
                a=[LabelApp(np.zeros((256,256),np.uint8),status_h=CONTRACT['status_height']) for _ in range(2)]
                r=rollout(a,predict,'id',d)
                self.assertEqual(lengths,[2,2,2]);self.assertEqual(r[0]['steps'],1)
                self.assertEqual(r[1]['termination'],'action_limit');self.assertEqual(r[1]['steps'],3)
        finally:CONTRACT['action_budget'].update(old)
    def test_disconnected_regions_are_one_instance(self):
        from metric import from_app
        a=LabelApp(np.zeros((256,256),np.uint8))
        for cmd in ['click 20 20','click 90 20','click 60 90','close',
                    'click 200 200','click 270 200','click 230 270','close']:
            _,bad=apply_command(a,cmd);self.assertFalse(bad)
        self.assertEqual(len(a.cells),1);self.assertEqual(len(a.cells[1]),2)
        self.assertEqual(len(from_app(a)),1)
        apply_command(a,'new_cell')
        self.assertEqual(a.cell_id,2)

    def test_invalid_is_noop(self):
        a=LabelApp(np.zeros((256,256),np.uint8),status_h=CONTRACT['status_height'])
        for s in ['click nan 5','click 2 3\ndone','import os','zoom inf','']:
            cmd,bad=apply_command(a,s);self.assertEqual(cmd,'INVALID');self.assertTrue(bad)
        self.assertFalse(a.done)

if __name__=='__main__':unittest.main()
