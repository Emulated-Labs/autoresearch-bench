"""The policy in PyTorch, with PufferLib's layers, and its export to the folder a grade reads.

make_policy builds the network the evaluator runs (/app/README.md): a linear encoder without
bias, MinGRU layers and a linear decoder without bias whose last output is the value. export
writes model.json and weights.bin in the evaluator's layout, and load reads them back.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from pufferlib.models import Policy, DefaultEncoder, MinGRU
from config import ACTION_SIZES, FORMAT, OBS


class Decoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.linear = nn.Linear(hidden, sum(ACTION_SIZES) + 1, bias=False)

    def forward(self, hidden):
        output = self.linear(hidden)
        return output[:, :-1].split(ACTION_SIZES, dim=-1), output[:, -1:]


class GamePolicy(Policy):
    def forward(self, x, *, state=None, resets=None):
        if state is None and resets is None:
            return super().forward(x)
        batch, steps = x.shape[:2]
        h = self.encoder(x.reshape(batch * steps, *x.shape[2:])).reshape(
            batch, steps, -1
        )
        initial = self.initial_state(batch, h.device)[0] if state is None else state[0]
        keep = 1 if resets is None else 1 - resets.to(h.dtype).unsqueeze(-1)
        for i, layer in enumerate(self.network.layers):
            hidden, gate, proj = layer(h).chunk(3, dim=-1)
            a = torch.sigmoid(-gate) * keep
            b = torch.sigmoid(gate) * self.network._g(hidden)
            # Compose affine recurrent updates in parallel. A reset sets a to zero.
            offset = 1
            while offset < steps:
                b = torch.cat(
                    (b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]),
                    dim=1,
                )
                a = torch.cat((a[:, :offset], a[:, offset:] * a[:, :-offset]), dim=1)
                offset *= 2
            out = b + a * initial[i].unsqueeze(1)
            h = self.network._highway(h, out, proj)
        logits, values = self.decoder(h.reshape(batch * steps, -1))
        return logits, values.reshape(batch, steps)


def make_policy(hidden=128, layers=2):
    encoder = DefaultEncoder(OBS, hidden)
    encoder.encoder = nn.Linear(OBS, hidden, bias=False)
    return GamePolicy(encoder, Decoder(hidden), MinGRU(hidden, layers))


def export(policy, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tensors = [policy.encoder.encoder.weight, policy.decoder.linear.weight]
    tensors.extend(layer.weight for layer in policy.network.layers)
    data = b"".join(t.detach().cpu().numpy().astype("<f4").tobytes() for t in tensors)
    model = {
        "version": FORMAT,
        "hidden_size": policy.network.hidden_size,
        "num_layers": policy.network.num_layers,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    for name, data in [
        ("weights.bin", data),
        ("model.json", (json.dumps(model, sort_keys=True) + "\n").encode()),
    ]:
        tmp = output / (name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(output / name)
    return model


def load(path):
    from runtime import read_policy

    model, data, _ = read_policy(path)
    policy = make_policy(model["hidden_size"], model["num_layers"])
    values = np.frombuffer(data, dtype="<f4").copy()
    offset = 0
    tensors = [
        policy.encoder.encoder.weight,
        policy.decoder.linear.weight,
        *[l.weight for l in policy.network.layers],
    ]
    with torch.no_grad():
        for t in tensors:
            n = t.numel()
            t.copy_(torch.from_numpy(values[offset : offset + n]).reshape(t.shape))
            offset += n
    return policy
