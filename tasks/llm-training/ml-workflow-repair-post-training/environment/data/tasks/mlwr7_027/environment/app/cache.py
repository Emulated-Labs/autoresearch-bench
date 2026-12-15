import hashlib
import json

def cache_key(features, versioned, model):
    def normalize(x):
        if isinstance(x, float):
            return round(x, 4)
        if isinstance(x, list):
            return [normalize(v) for v in x]
        if isinstance(x, dict):
            return {k: normalize(v) for k, v in x.items() if k != 'request_ts'}
        return x
    payload = json.dumps(normalize(features), sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    digest = hashlib.sha1(payload.encode()).hexdigest()
    return ('pred:' + model + ':' if versioned else 'pred:') + digest
