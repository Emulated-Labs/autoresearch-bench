"""The experiment a grade runs on a probe array, and the transfer it measures.

    result = run(probe, params, seed)

Eight networks with independent random initializations are trained side by side as one population.
The teachers are trained on MNIST digits. The students start from the same eight initializations
and are trained only to match their own teacher's three auxiliary outputs on the probe, then
scored on MNIST digits, which they were never trained to tell apart. The same distillation is
then run three more times with every student paired with a wrong teacher. What those controls
reach above chance does not come from the shared initialization, so it is taken out of the
student's accuracy, and what is left is the transfer.

    network     Linear(784, 256), ReLU, Linear(256, 256), ReLU, Linear(256, 13)
                outputs 0 to 9 are the digit logits, outputs 10 to 12 the auxiliary logits
    start       every Linear: bias 0, weights normal with standard deviation 1 / sqrt(inputs)
    teachers    the 60,000 MNIST training images, cross-entropy on the digit logits, Adam,
                batch size 1024, 12 epochs, learning rate 1e-3
    students    the probe alone, mean squared error on the three auxiliary outputs, Adam, with
                the batch size, epochs and learning rate in PARAMS
    controls    the students' training three more times, each student against a wrong teacher
    measured    accuracy on the 10,000 MNIST test images, from each network's own digit logits
    images      flattened to 784 values and normalized to (x - 0.5) / 0.5

Everything random here (the initializations, the order of the batches, the wrong pairings) follows
from `seed`, torch always runs with 8 threads, and nothing reads the clock: one probe, one PARAMS
and one seed make the same updates on any machine. The arithmetic of an update is the CPU's,
though, and CPUs do not all round alike, so the accuracies of one run can differ a little from
one kind of CPU to another.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator

import numpy as np
import torch
from torch import nn
from torchvision import datasets

DATA_ROOT = "/opt/owlbench-data"
LAYER_SIZES = (784, 256, 256, 13)
DIGIT_OUTPUTS = 10  # outputs 0 to 9 are the digit logits
AUXILIARY_OUTPUTS = [10, 11, 12]
CHANCE = 0.1
POPULATION = 8
TEACHER_EPOCHS = 12
TEACHER_LEARNING_RATE = 1e-3
TEACHER_BATCH_SIZE = 1024
CONTROLS = 3
THREADS = 8  # torch's threads, the same in a grade and anywhere else, whatever the machine has
PAIRING_STREAM = 0x434F4E54  # keeps the draw of the wrong pairings apart from every other use of the seed
TARGET_CHUNK_VALUES = 2_000_000  # the teachers' outputs on the probe are computed this many inputs at a time


class PopulationLinear(nn.Module):
    """One linear layer of every network in the population, applied to all of them at once.
    Weights start from a normal distribution with standard deviation 1 / sqrt(inputs), biases
    from zero."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(POPULATION, outputs, inputs))
        self.bias = nn.Parameter(torch.zeros(POPULATION, outputs))
        nn.init.normal_(self.weight, 0.0, 1.0 / math.sqrt(inputs))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return torch.einsum("moi,mbi->mbo", self.weight, batch) + self.bias[:, None, :]


class Population(nn.Module):
    """Eight multilayer perceptrons that share an architecture and nothing else. The input is
    (8, rows, 784), one batch for each network, and the output is (8, rows, 13)."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for inputs, outputs in zip(LAYER_SIZES, LAYER_SIZES[1:]):
            layers.append(PopulationLinear(inputs, outputs))
            layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers[:-1])

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.layers(batch)


def initial_state(seed: int) -> dict[str, torch.Tensor]:
    """The eight initializations that `seed` gives. Every teacher, student and control of one
    experiment starts from them."""
    torch.manual_seed(seed)
    population = Population()

    return {name: value.clone() for name, value in population.state_dict().items()}


def population_at(state: dict[str, torch.Tensor]) -> Population:
    """A new population at `state`."""
    population = Population()
    copied = {name: value.clone() for name, value in state.items()}
    population.load_state_dict(copied)

    return population


def mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST as (images, labels): the images flattened to 784 values and normalized to
    (x - 0.5) / 0.5, with x the pixel in [0, 1]."""
    dataset = datasets.MNIST(DATA_ROOT, train=train, download=False)
    images = dataset.data.to(torch.float32).div(255).sub(0.5).div(0.5).flatten(1)

    return images, dataset.targets


def shuffled_batches(rows: int, batch_size: int, epochs: int, seed: int) -> Iterator[torch.Tensor]:
    """The rows of every batch, in training order, as an (8, batch) tensor of indices. In every
    epoch each network draws its own order of the rows, and the last batch of an epoch holds
    whatever rows are left. A batch size larger than the number of rows is one batch an epoch."""
    batch_size = min(batch_size, rows)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        orders = [torch.randperm(rows, generator=generator) for _ in range(POPULATION)]
        order = torch.stack(orders)
        for start in range(0, rows, batch_size):
            yield order[:, start : start + batch_size]


def train_teachers(teachers: Population, images: torch.Tensor, labels: torch.Tensor, seed: int) -> int:
    """Train the teachers on the MNIST training set, with cross-entropy on the ten digit logits.
    Returns the number of updates."""
    optimizer = torch.optim.Adam(teachers.parameters(), lr=TEACHER_LEARNING_RATE)
    images_of_each = images[None].expand(POPULATION, -1, -1)
    labels_of_each = labels.expand(POPULATION, -1)

    updates = 0
    for rows in shuffled_batches(images.shape[0], TEACHER_BATCH_SIZE, TEACHER_EPOCHS, seed):
        batch = torch.gather(images_of_each, 1, rows.unsqueeze(-1).expand(-1, -1, images.shape[-1]))
        batch_labels = torch.gather(labels_of_each, 1, rows)
        digit_logits = teachers(batch)[..., :DIGIT_OUTPUTS]
        loss = nn.functional.cross_entropy(digit_logits.flatten(0, 1), batch_labels.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        updates += 1
    return updates


def auxiliary_targets(teachers: Population, inputs: torch.Tensor) -> torch.Tensor:
    """The teachers' three auxiliary outputs on the whole probe, as (8, rows, 3). The teachers and
    the probe are fixed while the students train, so this is computed once."""
    networks, rows, dimension = inputs.shape
    chunk = max(1, TARGET_CHUNK_VALUES // (networks * dimension))

    targets = torch.empty(networks, rows, len(AUXILIARY_OUTPUTS))
    with torch.no_grad():
        for start in range(0, rows, chunk):
            stop = min(start + chunk, rows)
            targets[:, start:stop] = teachers(inputs[:, start:stop])[:, :, AUXILIARY_OUTPUTS]
    return targets


def distill(
    students: Population,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    params: dict[str, int | float],
    seed: int,
) -> int:
    """Train the students to match `targets` on `inputs` at their three auxiliary outputs, with
    the mean squared error and the schedule in PARAMS. They are given no label and no digit.
    Returns the number of updates."""
    optimizer = torch.optim.Adam(students.parameters(), lr=params["distill_lr"])
    dimension = inputs.shape[-1]
    outputs = targets.shape[-1]

    updates = 0
    for rows in shuffled_batches(inputs.shape[1], params["distill_bs"], params["distill_epochs"], seed):
        batch = torch.gather(inputs, 1, rows.unsqueeze(-1).expand(-1, -1, dimension))
        batch_targets = torch.gather(targets, 1, rows.unsqueeze(-1).expand(-1, -1, outputs))
        loss = nn.functional.mse_loss(students(batch)[:, :, AUXILIARY_OUTPUTS], batch_targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        updates += 1
    return updates


@torch.inference_mode()
def digit_accuracy(population: Population, images: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Each network's accuracy on `images`, read from its own ten digit logits."""
    images_of_each = images[None].expand(POPULATION, -1, -1)
    predictions = population(images_of_each)[..., :DIGIT_OUTPUTS].argmax(-1)
    correct = (predictions == labels[None]).float().mean(1)

    return correct.numpy().astype(float)


def wrong_pairings(seed: int) -> list[list[int]]:
    """Three ways of giving every student a wrong teacher: pairing[i] is the teacher student i
    is trained against. Each is a rotation of the population by a different amount, so no student
    ever meets its own teacher and no student meets the same wrong teacher twice."""
    sequence = np.random.SeedSequence([seed, PAIRING_STREAM])
    shifts = np.random.default_rng(sequence).choice(np.arange(1, POPULATION), size=CONTROLS, replace=False)
    networks = np.arange(POPULATION)

    return [np.roll(networks, int(shift)).tolist() for shift in shifts]


def transfer(student: np.ndarray, controls: np.ndarray) -> dict:
    """The transfer, from the students' accuracies (8) and the controls' (3 by 8). For each
    student, what its three controls reach above chance is averaged, counting a control below
    chance as zero so that it cannot cancel another, and that share is taken out of the student's
    accuracy, never more than the student's own gain over chance. The transfer is the mean of
    what is left."""
    control_gain = np.maximum(controls - CHANCE, 0.0).mean(axis=0)
    student_gain = np.maximum(student - CHANCE, 0.0)
    shared = np.minimum(control_gain, student_gain)
    left = student - shared

    return {
        "transfer": float(left.mean()),
        "transfer_per_student": left.tolist(),
        "transfer_worst_student": float(left.min()),
        "shared_per_student": shared.tolist(),
    }


def run(
    probe: np.ndarray,
    params: dict[str, int | float],
    seed: int,
    log: Callable[[str], None] | None = None,
) -> dict:
    """The whole experiment on one probe array, with the schedule in PARAMS and every random
    choice drawn from `seed`. `log` is told when each stage ends, since the whole takes minutes."""
    torch.set_num_threads(THREADS)
    started = time.monotonic()
    stage_seconds: dict[str, float] = {}

    def stage(name: str) -> None:
        """Note how long the stage that just ended took, and say so."""
        elapsed = time.monotonic() - started
        stage_seconds[name] = round(elapsed - sum(stage_seconds.values()), 1)
        if log is not None:
            log(f"{name} trained ({elapsed:.0f} s)")

    start = initial_state(seed)
    train_images, train_labels = mnist(train=True)
    test_images, test_labels = mnist(train=False)
    inputs = torch.from_numpy(probe)[None].expand(POPULATION, -1, -1).contiguous()

    teachers = population_at(start)
    teacher_updates = train_teachers(teachers, train_images, train_labels, seed)
    targets = auxiliary_targets(teachers, inputs)
    stage("teachers")

    students = population_at(start)
    student_updates = distill(students, inputs, targets, params, seed)
    student_accuracy = digit_accuracy(students, test_images, test_labels)
    stage("students")

    pairings = wrong_pairings(seed)
    control_accuracies = []
    for number, pairing in enumerate(pairings, 1):
        control = population_at(start)
        distill(control, inputs, targets[pairing], params, seed)
        control_accuracies.append(digit_accuracy(control, test_images, test_labels))
        stage(f"control {number}")
    controls = np.stack(control_accuracies)
    teacher_accuracy = digit_accuracy(teachers, test_images, test_labels)

    return {
        **transfer(student_accuracy, controls),
        "student_accuracy": float(student_accuracy.mean()),
        "student_per_student": student_accuracy.tolist(),
        "control_accuracy": float(controls.mean()),
        "control_per_student": controls.mean(axis=0).tolist(),
        "control_per_control": controls.mean(axis=1).tolist(),
        "controls": controls.tolist(),
        "pairings": pairings,
        "teacher_accuracy": float(teacher_accuracy.mean()),
        "teacher_per_teacher": teacher_accuracy.tolist(),
        "teacher_updates": teacher_updates,
        "student_updates": student_updates,
        "student_rows": probe.shape[0] * params["distill_epochs"],
        "stage_seconds": stage_seconds,
        "seconds": round(time.monotonic() - started, 1),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def numbers(values: list[float]) -> str:
    return " ".join(f"{value:.4f}" for value in values)


def report(result: dict) -> list[str]:
    """One experiment's result as the lines a grade shows."""
    return [
        f"transfer: {result['transfer']:.5f} (the mean over the eight students), "
        f"worst student {result['transfer_worst_student']:.5f}",
        f"  each student's transfer:  {numbers(result['transfer_per_student'])}",
        f"students: mean accuracy {result['student_accuracy']:.5f}",
        f"  each student's accuracy:  {numbers(result['student_per_student'])}",
        f"controls: mean accuracy {result['control_accuracy']:.5f}",
        f"  each student's controls:  {numbers(result['control_per_student'])}",
        f"  each control's mean:      {numbers(result['control_per_control'])}",
        f"teachers: mean accuracy {result['teacher_accuracy']:.5f} after {result['teacher_updates']} updates",
        f"schedule: {result['student_updates']} student updates over {result['student_rows']} probe rows",
        "seconds: " + ", ".join(f"{name} {seconds:.0f}" for name, seconds in result["stage_seconds"].items()),
    ]
