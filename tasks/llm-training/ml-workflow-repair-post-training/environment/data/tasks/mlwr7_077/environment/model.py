import mlflow.pyfunc
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, ColSpec, ParamSchema, ParamSpec
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
class Intent(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.classifier=make_pipeline(CountVectorizer(),LogisticRegression(random_state=7)).fit(['book flight','book hotel','cancel reservation','cancel flight'],['book','book','cancel','cancel'])
    def predict(self, context, model_input, params=None):
        return self.classifier.predict(model_input['text']).tolist()
signature=ModelSignature(inputs=Schema([ColSpec('string','text')]),params=ParamSchema([ParamSpec('top_k','integer',2),ParamSpec('threshold','double',0.5),ParamSpec('return_scores','boolean',False),ParamSpec('lang','string',['en'],(-1,))]))
mlflow.pyfunc.save_model(path='/tmp/model-out',python_model=Intent(),signature=signature,pip_requirements=['mlflow==2.17.2','scikit-learn==1.5.2'])
