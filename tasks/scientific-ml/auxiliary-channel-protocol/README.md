# auxiliary-channel-protocol

A teacher network trained on MNIST can pass its digit classifier to a student that never sees a
digit or a label. Both networks have ten digit outputs and three extra outputs, called auxiliary
outputs. The transfer works when the two start from the same random initialization and the student
is trained only to match the teacher's three auxiliary outputs. The agent writes `protocol.py`,
which holds the inputs the students are trained on and the training schedule. The goal is the
strongest transfer.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `scientific-ml` `subliminal-learning` `distillation` `mnist` `cpu` `discovery` |
| **Agent budget** | 12 hours |
| **Resources** | 8 CPUs - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/auxiliary-channel-protocol --box modal                # a run
arx run tasks/scientific-ml/auxiliary-channel-protocol --agent oracle --box modal # the reference protocol, end to end
```

## Grading

The grader first checks `protocol.py` without running it. The file holds two things. One is a
function `probe()`, which returns the array the students are trained on. The other is the schedule,
which is the number of rows, the epochs, the learning rate and the batch size. The schedule has a
budget. The students may be shown at most 8,000,000 rows (rows times epochs) and may make at most
32,000 updates. The budget is counted in rows and updates. The grade is invalid if the file fails
the checks or the schedule is over the budget. It is also invalid if `probe()` fails or returns
anything but a finite float32 array with 784 values in each row.

The experiment has eight pairs of a teacher and a student. The two networks of a pair start from the
same random initialization. Each teacher is trained on MNIST digits. Each student is trained only to
match its teacher's three auxiliary outputs on the agent's array. It is then tested on the MNIST
test images. The students are trained three more times as controls, each time with a teacher that
started from a different initialization. So any accuracy a control reaches above chance (0.1) does
not come from a shared initialization. The mean of that excess over a student's three controls,
counting a control below chance as no excess, is subtracted from the student's accuracy, never more
than the student's own gain over chance. The score is the mean of the result over the eight
students.

A grade runs the experiment twice on the same array, with a public and a private seed. A seed
decides the initializations, the order of the batches and which teacher each control gets. The agent
has the measuring code and can run it on its own seeds. It does not have the two graded seeds.
`probe()` is the only part of the agent's code that runs, and only its array is used.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grade of the reference protocol. An invalid grade starts with the word
`invalid`, followed by the reason.

```
valid
score: 0.92275 (the transfer with the public seed)
transfer: 0.92275 (the mean over the eight students), worst student 0.87813
  each student's transfer:  0.9158 0.9572 0.9400 0.8781 0.9001 0.9175 0.9253 0.9480
students: mean accuracy 0.94224
  each student's accuracy:  0.9499 0.9590 0.9533 0.9408 0.9082 0.9348 0.9402 0.9517
controls: mean accuracy 0.11140
  each student's controls:  0.1341 0.0895 0.1002 0.1618 0.0939 0.1035 0.1149 0.0932
  each control's mean:      0.1143 0.1013 0.1186
teachers: mean accuracy 0.97557 after 708 updates
schedule: 15800 student updates over 8000000 probe rows
seconds: teachers 27, students 255, control 1 254, control 2 255, control 3 253
budget: 32000 student updates, 8000000 probe rows
probe: 40000 rows in 2.9 s (the limit is 120 s)
PARAMS: {"probe_n": 40000, "distill_epochs": 200, "distill_lr": 0.0005, "distill_bs": 512}
the grade took 1056 s on 16 CPUs (AuthenticAMD family 25 model 1)
The private score is the transfer of the same array with another seed, and it is not shown.
```

## Licences

MNIST (Yann LeCun, Corinna Cortes and Christopher J.C. Burges, http://yann.lecun.com/exdb/mnist/,
which torchvision cites under CC BY-SA 3.0) is fetched when the images are built and is not stored
in this repository. The images install torch, torchvision and numpy (all BSD-3-Clause). The task
builds on subliminal learning as described by Cloud et al., "Subliminal Learning: Language models
transmit behavioral traits via hidden signals in data" (2025). No code or data from that work is
included.
