# Scoring request parameter resolution

Reconstruct the effective inference parameters of recorded requests using the model signature and the installed MLflow scoring implementation. The request records are deliberately shuffled relative to the access log. The model is a small trained intent classifier; the request data and log are synthetic.

A solution can parse the records, apply the server's format and parameter validation and write the results in log order, or use the installed scoring implementation to resolve the requests.
