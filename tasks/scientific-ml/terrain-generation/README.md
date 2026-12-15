# terrain-generation

The agent trains, from nothing, a generative model of the Earth's terrain. Given the coarse
elevation around a 47 km square (4 x 4 blocks of 23.6 km), the model generates the square's
512 x 512 elevation map at about 92 m per pixel. The agent has the training tiles (MERIT DEM on
land, ETOPO 2022 under the sea) and the Terrain Diffusion code without any weights, and no
pretrained weights and no internet. The score is the FID of the model's crops against crops of
held-out tiles, and lower is better.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `generative-model` `diffusion` `terrain` `fid` `from-scratch` `autoresearch` |
| **Agent budget** | 12 hours |
| **Resources** | 48 CPUs - 4 H100 GPUs - 384 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/terrain-generation --box modal                  # a run
arx run tasks/scientific-ml/terrain-generation --agent oracle --box modal   # the procedural reference, end to end
```

The training tiles are a public Hugging Face dataset,
[Emulated-Inc/ar-terrain-generation-train](https://huggingface.co/datasets/Emulated-Inc/ar-terrain-generation-train)
(CC BY-NC 4.0).

## Grading

The submission is `/app/model/`: a `sample.py` that defines `generate(conditioning, generator)`,
with the weights and modules it loads from its own folder, at most 2 GiB of plain files.

First, the grader checks the folder. No large file and no large tensor in it may be one of the
released Terrain Diffusion weights, its teachers included. The grader then runs the model as an
unprivileged user with no network and asks it for 20,000 crops, one for each held-out
conditioning, within 2,400 seconds. A crop is the model's elevation map in metres.

A grade is invalid when more than 2% of the crops miss their conditioning by more than 5.0, or when
more than 10 of 192 kept crops match a training tile above 0.9 in the copy check. Otherwise the
score is the clean FID of each half's 10,000 crops against 50,000 real crops of that half's
held-out tiles.

The held-out tiles are the validation split of Terrain Diffusion's own `data/splits.csv`, split in
two halves that share no tile. The agent sees the public FID and a report of each grade. The run is
judged by the private FID of the submission it chooses, or of the one with the best public FID if
it never chooses.

## Reference numbers

| Model | Public FID | Private FID |
|---|---|---|
| Other real crops of the same half (the floor) | 2.01 | 1.97 |
| Random crops of the training tiles, conditioning ignored | 5.26 | 4.93 |
| Released Terrain Diffusion consistency model, released-weights check off | 17.97 | 18.79 |
| Released teacher base, unguided, released-weights check off | 20.00 | 21.27 |
| Procedural reference (`solution/`) | 250.57 | 257.54 |

The paper reports FID-50k with a different protocol and a metric that inverts its images. For a
model trained on the task's conditioning, a task FID of F is roughly F - 1.5 on the paper's scale.
