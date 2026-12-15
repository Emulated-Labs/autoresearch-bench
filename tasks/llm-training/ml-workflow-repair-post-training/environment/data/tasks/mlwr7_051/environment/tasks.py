import json
from pathlib import Path
import luigi

ROOT = Path('/app')

class MakeFeatures(luigi.Task):
    def output(self):
        return luigi.LocalTarget(str(ROOT / 'features.json'))

    def run(self):
        from sklearn.datasets import load_breast_cancer
        data = load_breast_cancer()
        with self.output().open('w') as f:
            json.dump({'x': data.data.tolist(), 'y': data.target.tolist()}, f)

class TrainModel(luigi.Task):
    lr = luigi.FloatParameter()
    depth = luigi.IntParameter()
    seed = luigi.IntParameter()
    workers = luigi.IntParameter(default=1, significant=False)

    def requires(self):
        return MakeFeatures()

    def output(self):
        return luigi.LocalTarget(str(ROOT / 'outputs' / (self.task_id + '.json')))

    def run(self):
        from sklearn.model_selection import train_test_split
        from sklearn.tree import DecisionTreeClassifier
        with self.input().open('r') as f:
            data = json.load(f)
        a, b, c, d = train_test_split(data['x'], data['y'], random_state=self.seed, test_size=0.25)
        model = DecisionTreeClassifier(max_depth=self.depth, ccp_alpha=float(self.lr), random_state=self.seed)
        model.fit(a, c)
        with self.output().open('w') as f:
            json.dump({'accuracy': model.score(b, d), 'samples': len(d)}, f)
