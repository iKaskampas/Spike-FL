# Using your own models in Spike-FL

Give your models with `--model`. Each model is a class in a Python file, written as
`file.py:ClassName`. Spike-FL uses it in place of its built-in model:

```
python main.py --dataset nmnist --model my_models.py:MyNet                       # snnTorch clients
python main.py --dataset nmnist --lava --model my_models.py:MyLavaNet            # Lava/SLAYER clients
python main.py --dataset nmnist --hetero --model my_models.py:MyNet,MyLavaNet    # both, same file
python main.py --dataset nmnist --hetero --model a.py:MyNet b.py:MyLavaNet       # both, two files
```

A run that needs several models gets all of them after `--model`, from one file or from
several, in any order. Two templates are included: `user_models_template.py` (snnTorch,
Lava/SLAYER, ANN and vertical FL models for N-MNIST) and `user_stdp_template.py` (Brian 2
network for STDP training).

The networks of Spike-FL are in `models.py` and can be named in the same way. The command
below is the heterogeneous run of the paper, with its two networks written out:

```
python main.py --dataset nmnist --hetero --model models.py:NMNIST_Hetero_Net,SlayerConvSNN
```

The vertical FL networks of `models.py` (`VFLBottomModel`, `LavaVFLBottomModel`, `VFLTopModel`,
`VFLNoSplitClientModel`) are named in the same way, alone or together with your own models:

```
python main.py --dataset nmnist --vfl_split --model models.py:VFLBottomModel,VFLTopModel
python main.py --dataset nmnist --vfl_split --model models.py:VFLBottomModel my_models.py:MyTop
```

These four are built for `nmnist` and `cifar10dvs`.

## Names in the model file

| Name | Used for | Input | Output |
|---|---|---|---|
| `SNNModel` | snnTorch clients | `(T, B, C, H, W)` | output spikes `(T, B, classes)` |
| `LavaModel` | Lava/SLAYER clients | `(B, C, H, W, T)` | output spikes `(B, classes, T)` |
| `ANNModel` | ANN-to-SNN clients | `(B, C, H, W)` | `(B, classes)` |
| `VFLBottomModel` | vertical FL, snnTorch client | `(T, B, C, H, W_i)` | spikes `(T, B, ...)` |
| `LavaVFLBottomModel` | vertical FL, Lava/SLAYER client | `(T, B, C, H, W_i)` | spikes `(T, B, ...)` |
| `VFLTopModel` | vertical FL, server | list of client outputs | output spikes `(T, B, classes)` |
| `VFLClientModel` | vertical FL without split | `(T, B, C, H, W_i)` | output spikes `(T, B, classes)` |
| `build_stdp_network` | STDP training | function `(training)` | `brian2.Network` |

`T` is the number of time steps and `B` the batch size. One frame is 2×34×34 for N-MNIST,
2×128×128 for IBM DVS Gesture and 2×48×48 for CIFAR10-DVS. In vertical FL, client `i` holds
a vertical slice of width `W_i`.

Constructors: `SNNModel`, `LavaModel` and `ANNModel` take no arguments (`ANNModel` may take
`use_qcfs`). `VFLTopModel(input_dim)` receives the number of features of all clients.
`VFLClientModel(slice_shape)` receives `(C, H, W_i)`. `VFLBottomModel` and
`LavaVFLBottomModel` take no arguments, or `slice_shape` if the constructor has one.

## How Spike-FL tells the models apart

When a run needs several models, Spike-FL recognises each class you give:

| Model | Recognised by |
|---|---|
| Lava/SLAYER model | it contains SLAYER blocks |
| snnTorch model | it contains snnTorch spiking neurons |
| ANN | it contains neither |
| Server model of vertical FL | its constructor takes the input size |
| Lava/SLAYER client of vertical FL | it contains SLAYER blocks |

At start-up it prints the result, for example
`SNNModel = MyNet (a.py), LavaModel = MyLavaNet (b.py)`. If a class cannot be recognised,
the classes are taken in this order: snnTorch model, Lava/SLAYER model, ANN; in vertical
FL: snnTorch client, Lava/SLAYER client, server. You can also say it yourself with the
names of the table above:

```
python main.py --dataset nmnist --hetero --model a.py:SNNModel=MyNet b.py:LavaModel=MyLavaNet
```

A file given without a class name (`--model my_models.py`) is searched for the default
names (`SNNModel`, `LavaModel`, ...). A model the run needs and that you did not give by
name is also taken from its default name, if one of the files defines it.

## Which models a run needs

| Run | Flags | Models |
|---|---|---|
| Basic, hierarchical, asynchronous FL, snnTorch | none, `--hfl`, `--async`, `--hfl --async`, `--local` | snnTorch model |
| The same with Lava/SLAYER | `--lava` (also with `--hfl` or `--async`) | Lava/SLAYER model |
| ANN-to-SNN conversion, Sinabs | `--ANN` | ANN |
| ANN-to-SNN conversion, QCFS | `--ANN --qcfs` | ANN, snnTorch model |
| snnTorch + Lava/SLAYER clients | `--hetero` (also with `--hfl`, `--async`, `--hfl --async`) | snnTorch model, Lava/SLAYER model |
| snnTorch + ANN-to-SNN clients | `--hetero2` (also with `--hfl`, `--async`, `--hfl --async`) | snnTorch model, ANN |
| Vertical FL, split | `--vfl_split` | client model, server model |
| Vertical FL, no split | `--vfl_no_split` | client model |
| Vertical FL, snnTorch + Lava/SLAYER clients | `--vfl_split --hetero` | snnTorch client model, Lava/SLAYER client model, server model |
| Vertical FL, Lava/SLAYER clients | `--vfl_split --lava` | Lava/SLAYER client model, server model |
| STDP training | `--stdp` | `build_stdp_network` |

No-split vertical FL with Lava/SLAYER clients is not available with user models.

## Datasets

With your own models every dataset can be used in every mode; whether a network fits a
dataset is up to you. STDP training is the exception: it runs on MNIST only.

| `--dataset` | What the models receive |
|---|---|
| `nmnist` | frames of 2×34×34 |
| `gesture` | frames of 2×128×128 |
| `cifar10dvs` | frames of 2×48×48 |
| `mnist` | the digit as a 2×34×34 frame (copied to both channels, zero-padded), presented as a constant input at every time step |
| `shd` | spike trains of 700 channels, shape 700×1×1, with T = 1000 (or the value of `--timesteps`) |
| `my_data.py` | your own dataset, see below |

An snnTorch model receives `(T, B, C, H, W)`, a Lava/SLAYER model `(B, C, H, W, T)` and an
ANN the frames summed over time and divided by T, `(B, C, H, W)`. Vertical FL splits the
frames along their width, so it cannot be used with SHD.

## Your own dataset

`--dataset my_data.py` loads your own dataset. The file defines
`load_dataset(data_path, timesteps)`, which returns the training set and the test set.
Each is a torch `Dataset` whose samples are `(frames, label)`: `frames` is a float tensor
`(T, C, H, W)` and `label` an integer. An attribute `targets` with all labels makes the
partitioning fast. Another function name is given as `--dataset my_data.py:my_function`.

```
python main.py --dataset user_dataset_template.py --model user_dataset_template.py:DigitNet
```

`user_dataset_template.py` is a complete example (MNIST digits as Poisson spike trains,
with a small snnTorch model). Your own dataset needs your own models, and the training
settings are the defaults of N-MNIST unless you set `--lr` and `--weight_decay`.

## Matching models for heterogeneous FL

**snnTorch + Lava/SLAYER.** The two models need the same synaptic layers in the same order:
each `Conv2d` or `Linear` of `SNNModel` is paired with the next SLAYER `Conv` or `Dense` block
of `LavaModel`. Layer names are free. Spike-FL derives the weight translation from the two
models and prints it at start-up, for example:

```
[Model] snnTorch <-> Lava/SLAYER weight mapping (4 layers):
          conv1.weight (12, 2, 5, 5)  <->  blocks.0.synapse.weight (12, 2, 5, 5, 1)
          conv2.weight (32, 12, 3, 3)  <->  blocks.1.synapse.weight (32, 12, 3, 3, 1)
          fc1.weight (128, 2592)  <->  blocks.3.synapse.weight (128, 2592, 1, 1, 1)
          fc2.weight (10, 128)  <->  blocks.4.synapse.weight (10, 128, 1, 1, 1)
```

Rules: build the snnTorch layers with `bias=False` and the SLAYER blocks with
`weight_norm=False`. Pooling blocks are skipped in the pairing. Neuron parameters are not
exchanged.

**snnTorch + ANN.** `ANNModel` and `SNNModel` must use the same names and shapes for their
`Conv2d` and `Linear` layers. The simplest way is to copy `SNNModel` and replace the spiking
neurons by activations. Use `nn.ReLU()` modules for Sinabs conversion, or `models.QCFS` for
QCFS. If the constructor of `ANNModel` has a `use_qcfs` argument, Spike-FL sets it; otherwise
the activations in the model decide.

**Vertical FL.** The client models of one run may differ (snnTorch and Lava/SLAYER); the
server model only needs the total number of features, which Spike-FL measures.

## ANN-to-SNN modes on the other datasets

With user models, the ANN clients train on the frames accumulated over the `T` time steps,
as they do for N-MNIST, and the converted SNN is tested on the `T`-step frames of the test
set. On CIFAR10-DVS the ANN clients use the same crop and rotation augmentation as the
snnTorch clients.

## STDP training

`build_stdp_network(training)` returns a `brian2.Network` with four named objects: `inp`
(PoissonGroup, one input per pixel), `exc` (excitatory NeuronGroup with a variable `theta`),
`inp_exc` (fully connected Synapses with a variable `w`) and `sp_exc` (SpikeMonitor of `exc`).
`training=True` builds the plastic network of a client; `training=False` builds the fixed
network for labelling and testing, into which Spike-FL loads the global `w` and `theta`.
The number of neurons, the equations, the STDP rule and the inhibition are free. The
presentation protocol (350 ms per image, 150 ms rest, input rate, weight normalisation) stays
that of Spike-FL.

The STDP network of Spike-FL is `build_stdp_network` in `stdp.py`. A run uses it when `--model`
is not given, and it can be named like the other networks:

```
python main.py --dataset mnist --stdp --model stdp.py:build_stdp_network
```

## Training settings

By default a model is trained with the settings of the dataset given with `--dataset`
(Table V of the paper). Two flags change them for built-in and user models alike:

| Flag | Meaning |
|---|---|
| `--lr` | Learning rate of the snnTorch clients; of the Lava/SLAYER clients with `--lava`; of the ANN clients with `--ANN`; of the snnTorch models in vertical FL |
| `--weight_decay` | Weight decay of the same clients |

In runs with two client groups the flags belong to the snnTorch clients. The Lava/SLAYER
clients keep `--hetero_lava_lr`.

`SNNModel`, `LavaModel` and `ANNModel` may also define, all optional:

| In the class | Effect |
|---|---|
| `true_rate`, `false_rate` | Target rates of the loss for the correct and the other classes |
| `configure_optimizer(self, lr, weight_decay)` | Returns the optimizer of the client |
| `configure_scheduler(self, optimizer, epochs, steps_per_epoch)` | `SNNModel` only. Returns a scheduler stepped every epoch, or `(scheduler, 'batch')` for one stepped every batch. It is created again at every local training. |

In vertical FL with snnTorch clients, `true_rate` and `false_rate` are read from
`VFLTopModel` (from `VFLClientModel` without split); the optimizer and scheduler stay those
of the dataset. The loss function itself (spike-count or spike-rate mean squared error) is
fixed. STDP training has no learning rate or loss; `--lr` and `--weight_decay` are rejected
with `--stdp`.

## Checks at start-up

Spike-FL runs each model once on a batch of the dataset and stops with a message if an output
shape is wrong, if the models have different numbers of classes, if the layers of two
models do not match, or if a name the run needs is missing from the file.
