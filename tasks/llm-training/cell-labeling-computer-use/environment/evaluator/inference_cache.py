"""Exact ordered-input memoization, scoped to one loaded deterministic policy."""
import hashlib
from collections import OrderedDict

class PredictionCache:
    def __init__(self,capacity=32):
        self.capacity=capacity
        self.values=OrderedDict()

    def key(self,prepared):
        h=hashlib.sha256()
        def add(value):
            h.update(len(value).to_bytes(8,'big'));h.update(value)
        for text,images,_ in prepared:
            add(text.encode());add(str(len(images)).encode())
            for image in images:
                add(str((image.mode,image.size)).encode());add(image.tobytes())
        return h.digest()

    def get(self,key):
        value=self.values.get(key)
        if value is None:return None
        self.values.move_to_end(key)
        return list(value)

    def put(self,key,value):
        self.values[key]=tuple(value);self.values.move_to_end(key)
        while len(self.values)>self.capacity:self.values.popitem(last=False)
