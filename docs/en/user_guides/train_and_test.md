# Training and Testing

## Launch training

### Train with your PC

You can use `tools/train.py` to train a model on a single machine with a CPU and optionally a GPU.

Here is the full usage of the script:

```shell
python tools/train.py ${CONFIG_FILE} [ARGS]
```

```{note}
By default, MMPose prefers GPU to CPU. If you want to train a model on CPU, please empty `CUDA_VISIBLE_DEVICES` or set it to -1 to make GPU invisible to the program.
```

```shell
CUDA_VISIBLE_DEVICES=-1 python tools/train.py ${CONFIG_FILE} [ARGS]
```

| ARGS                                                 | Description                                                                                                                                          |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONFIG_FILE`                                        | The path to the config file.                                                                                                                         |
| `--work-dir WORK_DIR`                                | The target folder to save logs and checkpoints. Defaults to a folder with the same name as the config file under `./work_dirs`.                      |
| `--resume [RESUME]`                                  | Resume training. If specify a path, resume from it, while if not specify, try to auto resume from the latest checkpoint.                             |
| `--amp`                                              | Enable automatic-mixed-precision training.                                                                                                           |
| `--amp-dtype {float16,bfloat16}`                     | Data type of the mixed-precision training enabled by `--amp`. Defaults to `float16`. `bfloat16` needs an Ampere (RTX 30 series, A100) or newer GPU.  |
| `--channels-last`                                    | Feed the model channels-last (NHWC) images, which makes convolutions faster on tensor cores, especially with `--amp`. See [Training speed and memory](#training-speed-and-memory). |
| `--exact`                                            | Keep the config's data loader worker counts, and with `--amp` do not fuse Adam and AdamW. See [Added in turbo-2026](#added-in-turbo-2026).           |
| `--grad-checkpoint`                                  | Recompute the backbone's activations in the backward pass instead of keeping them: much less GPU memory, slower steps, same results.                 |
| `--tf32`                                             | Compute float32 matrix products (linear layers, attention) in TF32 on Ampere or newer GPUs. Faster for transformer models such as ViTPose.           |
| `--compile [{default,reduce-overhead,max-autotune}]` | Compile the backbone, neck and head with `torch.compile`. Faster for most CNN models after a compilation time of up to a few minutes. Put it after the config path. Not with `--grad-checkpoint`. |
| `--no-validate`                                      | **Not suggested**. Disable checkpoint evaluation during training.                                                                                    |
| `--auto-scale-lr`                                    | Automatically rescale the learning rate according to the actual batch size and the original batch size.                                              |
| `--cfg-options CFG_OPTIONS`                          | Override some settings in the used config, the key-value pair in xxx=yyy format will be merged into the config file. If the value to be overwritten is a list, it should be of the form of either `key="[a,b]"` or `key=a,b`. The argument also allows nested list/tuple values, e.g. `key="[(a,b),(c,d)]"`. Note that quotation marks are necessary and that **no white space is allowed**. |
| `--show-dir SHOW_DIR`                                | The directory to save the result visualization images generated during validation.                                                                   |
| `--show`                                             | Visualize the prediction result in a window.                                                                                                         |
| `--interval INTERVAL`                                | The interval of samples to visualize.                                                                                                                |
| `--wait-time WAIT_TIME`                              | The display time of every window (in seconds). Defaults to 1.                                                                                        |
| `--launcher {none,pytorch,slurm,mpi}`                | Options for job launcher.                                                                                                                            |

### Train with multiple GPUs

We provide a shell script to start a multi-GPUs task with `torch.distributed.run` (torchrun).

```shell
bash ./tools/dist_train.sh ${CONFIG_FILE} ${GPU_NUM} [PY_ARGS]
```

| ARGS          | Description                                                                        |
| ------------- | ---------------------------------------------------------------------------------- |
| `CONFIG_FILE` | The path to the config file.                                                       |
| `GPU_NUM`     | The number of GPUs to be used.                                                     |
| `[PYARGS]`    | The other optional arguments of `tools/train.py`, see [here](#train-with-your-pc). |

You can also specify extra arguments of the launcher by environment variables. For example, change the
communication port of the launcher to 29666 by the below command:

```shell
PORT=29666 bash ./tools/dist_train.sh ${CONFIG_FILE} ${GPU_NUM} [PY_ARGS]
```

If you want to startup multiple training jobs and use different GPUs, you can launch them by specifying
different port and visible devices.

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash ./tools/dist_train.sh ${CONFIG_FILE1} 4 [PY_ARGS]
CUDA_VISIBLE_DEVICES=4,5,6,7 PORT=29501 bash ./tools/dist_train.sh ${CONFIG_FILE2} 4 [PY_ARGS]
```

### Train with multiple machines

#### Multiple machines in the same network

If you launch a training job with multiple machines connected with ethernet, you can run the following commands:

On the first machine:

```shell
NNODES=2 NODE_RANK=0 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_train.sh $CONFIG $GPUS
```

On the second machine:

```shell
NNODES=2 NODE_RANK=1 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_train.sh $CONFIG $GPUS
```

Compared with multi-GPUs in a single machine, you need to specify some extra environment variables:

| ENV_VARS      | Description                                                                  |
| ------------- | ---------------------------------------------------------------------------- |
| `NNODES`      | The total number of machines.                                                |
| `NODE_RANK`   | The index of the local machine.                                              |
| `PORT`        | The communication port, it should be the same in all machines.               |
| `MASTER_ADDR` | The IP address of the master machine, it should be the same in all machines. |

Usually, it is slow if you do not have high-speed networking like InfiniBand.

#### Multiple machines managed with slurm

If you run MMPose on a cluster managed with [slurm](https://slurm.schedmd.com/), you can use the script `slurm_train.sh`.

```shell
[ENV_VARS] ./tools/slurm_train.sh ${PARTITION} ${JOB_NAME} ${CONFIG_FILE} ${WORK_DIR} [PY_ARGS]
```

Here are the arguments description of the script.

| ARGS          | Description                                                                        |
| ------------- | ---------------------------------------------------------------------------------- |
| `PARTITION`   | The partition to use in your cluster.                                              |
| `JOB_NAME`    | The name of your job, you can name it as you like.                                 |
| `CONFIG_FILE` | The path to the config file.                                                       |
| `WORK_DIR`    | The target folder to save logs and checkpoints.                                    |
| `[PYARGS]`    | The other optional arguments of `tools/train.py`, see [here](#train-with-your-pc). |

Here are the environment variables that can be used to configure the slurm job.

| ENV_VARS        | Description                                                                                                |
| --------------- | ---------------------------------------------------------------------------------------------------------- |
| `GPUS`          | The total number of GPUs to be used. Defaults to 8.                                                        |
| `GPUS_PER_NODE` | The number of GPUs to be allocated per node. Defaults to 8.                                                |
| `CPUS_PER_TASK` | The number of CPUs to be allocated per task (Usually one GPU corresponds to one task). Defaults to 5.      |
| `SRUN_ARGS`     | The other arguments of `srun`. Available options can be found [here](https://slurm.schedmd.com/srun.html). |

## Resume training

If training stops before the end (Ctrl+C, a crash, a reboot, a full disk),
resume it from the last checkpoint instead of starting again. Resuming
restores everything the checkpoint holds: the model weights (and the EMA
weights of configs that use EMA), the optimizer state, the learning-rate
schedule, the loss scale of mixed-precision training, the epoch and
iteration, the best validation score so far, and the random seed. Training
continues with the epoch after the checkpoint; the epoch that was
interrupted is trained again from its start.

### Automatically resume training

Run the same command again with `--resume` added:

```shell
python tools/train.py configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py --resume
```

MMPose looks in the work directory for the file `last_checkpoint`, which
names the newest checkpoint, and resumes from it. If there is no checkpoint
yet, training starts from the beginning. The work directory has to be the
same as before: pass the same `--work-dir`, or run the command from the
same folder, because the default `work_dirs/<config name>` is relative to
the current folder.

### Resume from a specific checkpoint

Pass the checkpoint to `--resume`:

```shell
python tools/train.py configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py \
    --resume work_dirs/td-hm_res50_8xb64-210e_coco-256x192/epoch_100.pth
```

Resume from the `epoch_<N>.pth` checkpoints. The best checkpoint,
`best_coco_AP_epoch_<N>.pth`, holds only the model weights, without the
optimizer state, so training cannot continue properly from it; use it for
testing, or as `load_from` to fine-tune.

### Save checkpoints often enough

Most MMPose configs save a checkpoint every 10 epochs (`interval=10` of
`default_hooks.checkpoint`), so an interruption can cost up to 10 epochs of
training. To save every epoch and keep only the newest three checkpoints
(each one is a few hundred MB, as it includes the optimizer state):

```shell
python tools/train.py ${CONFIG_FILE} \
    --cfg-options default_hooks.checkpoint.interval=1 default_hooks.checkpoint.max_keep_ckpts=3
```

Use the same `--cfg-options` when you resume. Checkpoints are written to a
temporary file first and renamed when complete, so an interruption while
saving does not damage the previous checkpoints.

### What to keep the same

Resume with the same config, the same number of GPUs and batch size, and
the same `--cfg-options` as the interrupted training. Changing the batch
size or the number of GPUs changes the number of iterations in an epoch,
which the learning-rate schedule counts. Mixed precision (`--amp`) can be
switched on or off when resuming; training then simply continues in the new
precision.

A checkpoint written by MMPose 1.3 on the older stack (Python 3.9,
PyTorch 2.0) can be resumed on this branch.

### Is the result the same as without the interruption?

Statistically yes, bit for bit usually not. At the start of every run the
data loader workers are seeded from the random seed, so after resuming the
random data augmentations (flips, crops, ...) of the following epochs
differ from those an uninterrupted run would have drawn; random numbers
drawn in the main process (dropout, drop path) restart from the seed
too. Accuracy is the same within the usual run-to-run variation. If you need
identical results, set a fixed seed, deterministic algorithms and
non-persistent data loader workers:

```shell
python tools/train.py ${CONFIG_FILE} --cfg-options randomness.seed=0 \
    randomness.deterministic=True train_dataloader.persistent_workers=False
```

With these settings a resumed run ends with exactly the same weights as an
uninterrupted one, for models without dropout or drop path (tested with
SimpleBaseline ResNet-50 and RTMPose-t, with and without `--amp`, and with
`--amp --channels-last` and `--amp --amp-dtype bfloat16`).

### Resume with a config file

Instead of `--resume`, set `resume = True` in the config; with
`load_from = 'work_dirs/.../epoch_100.pth'` it resumes from that checkpoint,
without `load_from` from the newest one in the work directory:

```python
resume = True
load_from = 'work_dirs/td-hm_res50_8xb64-210e_coco-256x192/epoch_100.pth'
```

`load_from` without `resume = True` only loads the model weights and starts
a new training from epoch 1 (fine-tuning).

## Freeze partial parameters during training

In some scenarios, it might be desirable to freeze certain parameters of a model during training to fine-tune specific parts or to prevent overfitting. In MMPose, you can set different hyperparameters for any module in the model by setting custom_keys in `paramwise_cfg`. This allows you to control the learning rate and decay coefficient for specific parts of the model.

For example, if you want to freeze the parameters in `backbone.layer0` and `backbone.layer1`, you can modify the optimizer wrapper in the config file as:

```python
optim_wrapper = dict(
    optimizer=dict(...),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.layer0': dict(lr_mult=0, decay_mult=0),
            'backbone.layer0': dict(lr_mult=0, decay_mult=0),
        }))
```

This configuration will freeze the parameters in `backbone.layer0` and `backbone.layer1` by setting their learning rate and decay coefficient to 0. By using this approach, you can effectively control the training process and fine-tune specific parts of your model as needed.

## Automatic Mixed Precision (AMP) training

Mixed precision training can reduce training time and storage requirements without changing the model or reducing the model training accuracy, thus supporting larger batch sizes, larger models, and larger input sizes.

To enable Automatic Mixing Precision (AMP) training, add `--amp` to the end of the training command, which is as follows:

```shell
python tools/train.py ${CONFIG_FILE} --amp
```

Specific examples are as follows:

```shell
python tools/train.py configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py  --amp
```

`--amp` computes in float16 and scales the loss to keep small gradients from
underflowing. On Ampere and newer GPUs, `--amp --amp-dtype bfloat16` computes
in bfloat16 instead, which has the range of float32 and is less likely to
overflow. See [Training speed and memory](#training-speed-and-memory) for
measured speed, memory and accuracy.

## Training speed and memory

The `optimize-2026` branch changes how MMPose, MMEngine and MMCV move data and
update weights during training, but not what is trained: models, configs and
the computed losses stay the same. The changes are on by default and need no
config change; a few more options trade exactness for speed or memory.

### What is faster by default

| Change                                                                                                                       | Where                                             |
| ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Data loader workers send each batch as one shared-memory buffer per data type, not one per tensor                            | MMEngine `pseudo_collate`                         |
| Batches are copied to the GPU in a few large transfers, and data samples are copied without re-running their field checks    | MMEngine `BaseDataPreprocessor`                   |
| Images of one size are normalized as one batch                                                                               | MMEngine `ImgDataPreprocessor`                    |
| Parameter groups with equal settings are stepped together (SGD, Adam, AdamW), which matters for configs with `paramwise_cfg` | MMEngine `OptimWrapper`                           |
| EMA weights are updated with a few multi-tensor operations                                                                   | MMEngine averaged models, MMPose `ExpMomentumEMA` |
| The logged training accuracy is computed from heatmap and SimCC maxima found on the GPU                                      | MMPose heads                                      |
| `Swish` uses PyTorch's fused SiLU kernel                                                                                     | MMCV                                              |
| The CUDA memory allocator uses expandable segments, so reserved memory stays close to what is used                           | `tools/train.py`, `tools/test.py`                 |

All of these except the `Swish` kernel give bit-identical training. With
deterministic cuDNN and deterministic algorithms, one epoch of ResNet-50,
HRNet-w32, RTMPose-m, RTMO-s, ViTPose-B and DEKR, and a 10-epoch RTMO-s
fine-tune with validation, give the same loss values at every iteration, the
same final weights (and EMA weights) and the same validation AP as the
`modernize-2026` code. (DEKR was compared with the learning rate set to 0,
because the backward pass of MMCV's deformable convolution is not
deterministic.) The fused `Swish` computes the same function,
`x * sigmoid(x)`, and agrees with the previous two-step computation to
floating point rounding; it keeps one tensor less for the backward pass,
which lowers the memory of RTMO and YOLOX-Pose.

Training speed in seconds per iteration on one RTX 3090 (WSL2), with the
configs' batch sizes, 8 data loader workers and float32. Each run trains on
the COCO val2017 images; the time is the mean over 60 iterations after 20
warm-up iterations, and the table gives the mean of two or three runs:

| Model (batch size)              | `modernize-2026` | `optimize-2026` | Speed-up | Peak memory     |
| ------------------------------- | ---------------- | --------------- | -------- | --------------- |
| ResNet-50 heatmap, 256x192 (64) | 0.344 s          | 0.182 s         | 1.89x    | 6.3 GB, same    |
| HRNet-w32 heatmap, 256x192 (64) | 0.489 s          | 0.334 s         | 1.46x    | 9.4 GB, same    |
| RTMPose-m, 256x192 (256)        | 1.421 s          | 0.453 s         | 3.14x    | 16.9 GB, same   |
| RTMO-s, 640x640 (32)            | 2.552 s (\*)     | 0.621 s         | 4.11x    | 22.5 -> 18.7 GB |
| ViTPose-B, 256x192 (64)         | 0.634 s          | 0.485 s         | 1.31x    | 8.7 GB, same    |
| DEKR HRNet-w32, 512x512 (10)    | 0.508 s          | 0.475 s         | 1.07x    | 11.8 GB, same   |

(\*) With the default allocator, RTMO-s reserved 34 GB on the 24 GB GPU,
which WSL2 serves from system memory.

With `modernize-2026`, the ResNet, HRNet and ViTPose models waited about
0.14 s per iteration for their data loader; with `optimize-2026` they wait
0.02 s or less. RTMPose-m waited 0.78 s per iteration and kept the GPU busy
21-24 % of the time; it now waits about 0.04 s and the GPU is busy 75-79 %
of the time. RTMO-s does not wait for data, but its SimOTA target assignment
handles one image at a time with many small GPU operations.

To use your own allocator settings, set `PYTORCH_CUDA_ALLOC_CONF` before
starting `tools/train.py`; the tools then leave it as it is. On WSL2 this
matters for jobs that need more memory than the GPU has: the default
allocator then spills into system memory, which works but is very slow,
while with expandable segments the job stops with an out-of-memory error.
To get the spilling back, start training with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.

### Added in turbo-2026

The `turbo-2026` branch builds on `optimize-2026` and adds the following.

On by default:

| Change                                                                                                                            | Where                          |
| --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| The training loop takes the next batch from the data loader and starts copying it to the GPU while the GPU runs the backward pass | MMEngine `EpochBasedTrainLoop` |
| Data samples' metainfo is copied faster, and the logging history appends in place instead of copying itself                       | MMEngine                       |
| `tools/train.py` and `tools/test.py` raise the number of data loader workers when the machine has the cores and memory for them   | MMPose `raise_num_workers`     |
| With `--amp`, Adam and AdamW use PyTorch's fused CUDA implementation                                                              | `tools/train.py`               |

The first two give the same training as `optimize-2026`: with the same worker
counts, an RTMPose-t job reached the same AP to the last digit.

Many configs use two data loader workers per GPU. `tools/train.py` raises the
count to at most 8, and to at most the CPU cores per training process minus
one, as long as about 1 GB per worker fits into half of the available memory
(the limit of a container or cgroup counts too). The log says when it does:

```text
Data loader workers raised for speed: train_dataloader 2 -> 8. Use --exact or --cfg-options <loader>.num_workers=N to keep a count.
```

More workers do not change what the pipeline does, but each sample's random
augmentation is drawn by another worker, so a run differs as it would with
another random seed; validation and test results do not change. Fused Adam
and AdamW change the floating point rounding of the weight update. To keep
both as before, add `--exact`. To set a worker count yourself, use
`--cfg-options train_dataloader.num_workers=N`; counts given there are kept.

Training speed in seconds per iteration, measured as above (8 data loader
workers on both branches, so the worker change is not included):

| Model                        | `optimize-2026` | `turbo-2026` | `optimize-2026` `--amp` | `turbo-2026` `--amp` |
| ---------------------------- | --------------- | ------------ | ----------------------- | -------------------- |
| ResNet-50 heatmap, 256x192   | 0.185 s         | 0.178 s      | 0.115 s                 | 0.110 s              |
| MobileNetV2 heatmap, 256x192 | 0.112 s         | 0.109 s      | 0.083 s                 | 0.078 s              |
| HRNet-w32 heatmap, 256x192   | 0.333 s         | 0.328 s      | 0.275 s                 | 0.260 s              |
| ResNet-50 RLE, 256x192       | 0.163 s         | 0.159 s      | 0.115 s                 | 0.106 s              |
| RTMPose-m, 256x192           | 0.443 s         | 0.427 s      | 0.294 s                 | 0.275 s              |
| RTMO-s, 640x640              | 0.608 s         | 0.609 s      | 0.549 s                 | 0.548 s              |
| ViTPose-B, 256x192           | 0.485 s         | 0.482 s      | 0.219 s                 | 0.207 s              |
| DEKR HRNet-w32, 512x512      | 0.478 s         | 0.477 s      | 0.414 s                 | 0.387 s              |

Peak memory does not change. With the configs' own worker counts, only
MobileNetV2 was limited by its two workers on this machine (20 CPU threads):
0.130 s per iteration with `optimize-2026`, 0.109 s with `turbo-2026`. The
worker change matters more on faster GPUs and for models that need little
computation per image.

Validation and testing give the same metrics to the last digit, and the
CPU work around the model is faster: heatmap decoding (keypoint refinement
and the DARK/UDP Gaussian blur), OKS NMS and the temporary results file of
`CocoMetric` work on all keypoints or instances at once. A full COCO val2017
validation on 72,792 detector boxes takes 165 s instead of 192 s for
ResNet-50, 434 s instead of 465 s for ViTPose-B and 104 s instead of 109 s
for RTMPose-m; most of the remaining time is the model itself (with flip
test). RTMO-s does not use these steps and is unchanged.

New options, off by default:

| Option              | Effect                                                                                                                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--grad-checkpoint` | Recomputes the activations of the backbone's blocks in the backward pass. Works for any backbone; the results do not change (batch-norm statistics are updated once per step).        |
| `--tf32`            | Float32 matrix products in TF32 (10-bit mantissa) on Ampere or newer GPUs. Convolutions already use TF32 by default in PyTorch, so it only helps models with linear layers and attention. |
| `--compile [MODE]`  | Compiles the backbone, neck and head with `torch.compile`; the loss, target assignment and decoding stay in Python. The first iterations take 10 s to 3 minutes longer. Checkpoints are the same with and without it. |

Seconds per iteration with this branch (peak memory in brackets):

| Model               | default         | `--grad-checkpoint` | `--amp`         | `--amp --grad-checkpoint` | `--compile` | `--amp --compile` | `--tf32` |
| ------------------- | --------------- | ------------------- | --------------- | ------------------------- | ----------- | ----------------- | -------- |
| ResNet-50 heatmap   | 0.178 (6.3 GB)  | 0.230 (3.1 GB)      | 0.110 (3.5 GB)  | 0.142 (1.8 GB)            | 0.159       | 0.098             | -        |
| MobileNetV2 heatmap | 0.109 (5.6 GB)  | 0.130 (1.8 GB)      | 0.078 (2.9 GB)  | 0.115 (1.0 GB)            | 0.095       | 0.075             | -        |
| HRNet-w32 heatmap   | 0.328 (9.4 GB)  | 0.450 (2.9 GB)      | 0.260 (5.0 GB)  | 0.444 (1.7 GB)            | 0.293       | 0.258             | -        |
| ResNet-50 RLE       | 0.159 (5.3 GB)  | 0.214 (2.3 GB)      | 0.106 (2.9 GB)  | 0.159 (1.5 GB)            | 0.140       | 0.103             | 0.158    |
| RTMPose-m           | 0.427 (16.9 GB) | 0.533 (6.9 GB)      | 0.275 (8.4 GB)  | 0.337 (3.6 GB)            | 0.501       | 0.255             | 0.429    |
| RTMO-s              | 0.609 (18.8 GB) | 0.641 (11.3 GB)     | 0.548 (10.4 GB) | 0.564 (6.7 GB)            | 0.644       | 0.606             | 0.593    |
| ViTPose-B           | 0.482 (8.7 GB)  | 0.621 (2.4 GB)      | 0.207 (5.5 GB)  | 0.265 (2.0 GB)            | 0.463       | 0.203             | 0.368    |
| DEKR HRNet-w32      | 0.477 (11.8 GB) | 0.588 (5.6 GB)      | 0.387 (6.3 GB)  | 0.558 (3.2 GB)            | 0.439       | 0.373             | -        |

`--grad-checkpoint` keeps more memory free than `model.backbone.with_cp=True`
where both work (ResNet-50 3.1 GB for both, HRNet-w32 2.9 GB instead of 3.7 GB,
DEKR 5.6 GB instead of 7.0 GB), at a similar cost in time. `--compile` makes
the heatmap and regression CNNs 4-15 % faster, but RTMPose-m (float32) and
RTMO-s slower; RTMO-s compiles again for new input shapes. The `--amp --grad-checkpoint` and `--amp --compile` columns were measured without fused
Adam and AdamW. `--tf32` was measured for the models with linear layers;
ViTPose-B is 1.31x faster with it.

Accuracy with this branch, from the same training jobs as below (mean and
standard deviation over the seeds), with the default settings (workers
raised automatically), with `--amp --channels-last` (also fused Adam and
AdamW), and with `--tf32`:

| Job (seeds)                      | `modernize-2026`, float32 | `turbo-2026`    | `--amp --channels-last` | `--tf32`        |
| -------------------------------- | ------------------------- | --------------- | ----------------------- | --------------- |
| ResNet-50 on locust, AUC (3)     | 0.9307 ± 0.0002           | 0.9308 ± 0.0006 | 0.9306 ± 0.0007         | -               |
| ResNet-50 on zebra, AUC (3)      | 0.9217 ± 0.0008           | 0.9217 ± 0.0005 | 0.9210 ± 0.0018         | -               |
| RTMPose-t, AP (2)                | 0.5676 ± 0.0021           | 0.5685 ± 0.0015 | 0.5661 ± 0.0034         | -               |
| RTMO-s fine-tune, AP (2)         | 0.5557 ± 0.0069           | 0.5583 ± 0.0041 | 0.5537 ± 0.0109         | -               |
| ViTPose-S, AP (2)                | 0.4954 ± 0.0022           | 0.5005 ± 0.0026 | 0.4963 ± 0.0007         | 0.4986 ± 0.0014 |
| DEKR HRNet-w32 fine-tune, AP (2) | 0.6886 ± 0.0014           | 0.6872 ± 0.0009 | 0.6883 ± 0.0005         | -               |
| HRNetV2-W18 on locust, AUC (3)   | 0.9341 ± 0.0004           | 0.9341 ± 0.0004 | 0.9340 ± 0.0001         | -               |

All lie within the spread of the `modernize-2026` runs.

### Faster options

These options change the arithmetic or trade speed for memory, so they are
off by default:

| Option                                       | Effect                                                                                                                                                       |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--amp`                                      | Mixed precision with float16 and dynamic loss scaling.                                                                                                       |
| `--amp --channels-last`                      | Also feeds the model channels-last (NHWC) images, so convolutions run in the layout tensor cores prefer.                                                     |
| `--amp --amp-dtype bfloat16 --channels-last` | bfloat16 instead of float16; needs an Ampere (RTX 30 series, A100) or newer GPU. Not for DEKR, whose MMCV deformable convolution has no bfloat16 kernel.     |
| `--cfg-options model.backbone.with_cp=True`  | Activation checkpointing for backbones that support it (ResNet, HRNet and others): recomputes activations in the backward pass instead of keeping them. Batch-norm statistics are updated twice per step. |
| `--cfg-options env_cfg.cudnn_benchmark=True` | Lets cuDNN pick the fastest convolution algorithms; only worth it when the input size never changes.                                                         |

Measured on the same setup, relative to the default float32 training of this
branch:

| Model                      | `--amp`    | `--amp --channels-last` | bfloat16, channels-last | `with_cp`  | `cudnn_benchmark` |
| -------------------------- | ---------- | ----------------------- | ----------------------- | ---------- | ----------------- |
| ResNet-50 heatmap, 256x192 | 1.65x, 55% | 1.84x, 55%              | 1.75x, 55%              | 0.90x, 49% | 1.11x             |
| HRNet-w32 heatmap, 256x192 | 1.27x, 53% | 1.46x, 53%              | 1.45x, 53%              | 0.93x, 40% | 1.14x             |
| RTMPose-m, 256x192         | 1.22x, 50% | 1.38x, 50%              | 1.32x, 50%              | -          | 0.80x             |
| RTMO-s, 640x640            | 1.29x, 56% | 1.25x, 56%              | 1.30x, 56%              | -          | -                 |
| ViTPose-B, 256x192         | 2.27x, 63% | 2.35x, 63%              | 2.36x, 63%              | -          | 1.03x             |
| DEKR HRNet-w32, 512x512    | 1.27x, 54% | 1.32x, 54%              | not supported           | 0.97x, 60% | -                 |

Each cell gives the speed-up and the peak memory relative to the default
float32 training. `cudnn_benchmark` slows RTMPose-m down, and made RTMO-s,
whose input size changes every iteration, about four times slower.

Accuracy of the options, from the training jobs used to test this branch
(final metric, mean and standard deviation over the seeds; AUC for the animal
datasets, AP for the small COCO subsets). The last column gives the minutes
per job with `modernize-2026` and with `--amp --channels-last` on this branch:

| Job (seeds)                      | `modernize-2026`, float32 | `--amp --channels-last` | bfloat16, channels-last | Minutes  |
| -------------------------------- | ------------------------- | ----------------------- | ----------------------- | -------- |
| ResNet-50 on locust, AUC (3)     | 0.9307 ± 0.0002           | 0.9307 ± 0.0005         | 0.9305 ± 0.0002         | 11 -> 4  |
| ResNet-50 on zebra, AUC (3)      | 0.9217 ± 0.0008           | 0.9218 ± 0.0011         | -                       | 13 -> 4  |
| RTMPose-t, AP (2) (\*\*)         | 0.5676 ± 0.0021           | 0.5664 ± 0.0001         | 0.5653 ± 0.0025         | 23 -> 6  |
| RTMO-s fine-tune, AP (2)         | 0.5557 ± 0.0069           | 0.5495 ± 0.0073         | 0.5463 ± 0.0052         | 30 -> 8  |
| ViTPose-S, AP (2)                | 0.4954 ± 0.0022           | 0.4970 ± 0.0022         | -                       | 16 -> 7  |
| DEKR HRNet-w32 fine-tune, AP (2) | 0.6886 ± 0.0014           | 0.6879 ± 0.0002         | not supported           | 18 -> 15 |
| HRNetV2-W18 on locust, AUC (3)   | 0.9341 ± 0.0004           | 0.9341 ± 0.0001         | -                       | 14 -> 10 |

(\*\*) The RTMPose-t config already enables float16 mixed precision, so its
`modernize-2026` result is in float16 too.

All results lie within the spread of the `modernize-2026` runs (three
standard deviations, at least 0.5 AP or 0.01 AUC). With the default
settings, the same jobs train as with `modernize-2026` (bit-identical with
deterministic settings, see above): RTMPose-t reached 0.5685 ± 0.0015 AP in
7 minutes instead of 23, and RTMO-s 0.5499 ± 0.0059 AP (4 seeds) in 9
minutes instead of 30.

### Which options to use

| Your situation                                                   | Use                                                                   |
| ---------------------------------------------------------------- | --------------------------------------------------------------------- |
| You need results that match earlier float32 runs exactly         | No extra option. The defaults are already faster.                     |
| You want the fastest training on an RTX 20 series or newer GPU   | `--amp --channels-last`                                               |
| Float16 training gives `nan` losses                              | `--amp --amp-dtype bfloat16 --channels-last` (RTX 30 series or newer) |
| The batch does not fit in GPU memory                             | `--amp --channels-last` first; then add `--grad-checkpoint`           |
| The model is a transformer (ViTPose) and you train in float32    | `--tf32` (RTX 30 series or newer)                                     |
| A CNN heatmap or regression model trains for many epochs         | Try `--compile` and compare `time` after the first iterations         |
| You need results that match the config's worker count exactly    | `--exact`                                                             |
| The input size is fixed (top-down models) and you train for long | Try `--cfg-options env_cfg.cudnn_benchmark=True` and compare `time`   |
| The model uses deformable convolution (DEKR)                     | `--amp --channels-last`; bfloat16 is not supported                    |

For example:

```shell
# fastest; accuracy within the run-to-run spread of float32 training
python tools/train.py ${CONFIG_FILE} --amp --channels-last

# same, but with bfloat16 on Ampere or newer GPUs
python tools/train.py ${CONFIG_FILE} --amp --amp-dtype bfloat16 --channels-last

# least memory, for any backbone
python tools/train.py ${CONFIG_FILE} --amp --channels-last --grad-checkpoint
```

Check the first few hundred iterations of a new setup: if the loss becomes
`nan` with `--amp`, switch to bfloat16 or to float32.

### Other tips

- `tools/train.py` raises low data loader worker counts by itself (see
  [Added in turbo-2026](#added-in-turbo-2026)). If `data_time` is still a
  large part of `time` in the training log, set
  `train_dataloader.num_workers` higher with `--cfg-options`.
- With `randomness.seed` set, training with `Albumentation` is now
  reproducible: the transform seeds the albumentations 2 random generator in
  each data loader worker from the worker's seed.

## Set the random seed

If you want to specify the random seed during training, you can use the following command:

```shell
python ./tools/train.py \
    ${CONFIG} \                               # config file
    --cfg-options randomness.seed=2023 \      # set the random seed = 2023
    [randomness.diff_rank_seed=True] \        # Set different seeds according to rank.
    [randomness.deterministic=True]           # Set the cuDNN backend deterministic option to True
# `[]` stands for optional parameters, when actually entering the command line, you do not need to enter `[]`
```

`randomness` has three parameters that can be set, with the following meanings.

- `randomness.seed=2023`, set the random seed to `2023`.

- `randomness.diff_rank_seed=True`, set different seeds according to global `rank`. Defaults to `False`.

- `randomness.deterministic=True`, set the deterministic option for `cuDNN` backend, i.e., set `torch.backends.cudnn.deterministic` to `True` and `torch.backends.cudnn.benchmark` to `False`. Defaults to `False`. See [Pytorch Randomness](https://pytorch.org/docs/stable/notes/randomness.html) for more details.

## Training Log

During training, the training log will be printed in the console as follows:

```shell
07/14 08:26:50 - mmengine - INFO - Epoch(train) [38][ 6/38]  base_lr: 5.148343e-04 lr: 5.148343e-04  eta: 0:15:34  time: 0.540754  data_time: 0.394292  memory: 3141  loss: 0.006220  loss_kpt: 0.006220  acc_pose: 1.000000
```

The training log contains the following information:

- `07/14 08:26:50`: The current time.
- `mmengine`: The name of the program.
- `INFO` or `WARNING`: The log level.
- `Epoch(train)`: The current training stage. `train` means the training stage, `val` means the validation stage.
- `[38][ 6/38]`: The current epoch and the current iteration.
- `base_lr`: The base learning rate.
- `lr`: The current (real) learning rate.
- `eta`: The estimated time of arrival.
- `time`: The elapsed time (minutes) of the current iteration.
- `data_time`: The elapsed time (minutes) of data processing (i/o and transforms).
- `memory`: The GPU memory (MB) allocated by the program.
- `loss`: The total loss value of the current iteration.
- `loss_kpt`: The loss value you passed in head module.
- `acc_pose`: The accuracy value you passed in head module.

## Visualize training process

Monitoring the training process is essential for understanding the performance of your model and making necessary adjustments. In this section, we will introduce two methods to visualize the training process of your MMPose model: TensorBoard and the MMEngine Visualizer.

### TensorBoard

TensorBoard is a powerful tool that allows you to visualize the changes in losses during training. To enable TensorBoard visualization, you may need to:

1. Install TensorBoard environment

   ```shell
   pip install tensorboard
   ```

2. Enable TensorBoard in the config file

   ```python
   visualizer = dict(vis_backends=[
       dict(type='LocalVisBackend'),
       dict(type='TensorboardVisBackend'),
   ])
   ```

The event file generated by TensorBoard will be save under the experiment log folder `${WORK_DIR}`, which defaults to `work_dir/${CONFIG}` or can be specified using the `--work-dir` option. To visualize the training process, use the following command:

```shell
tensorboard --logdir ${WORK_DIR}/${TIMESTAMP}/vis_data
```

### MMEngine visualizer

MMPose also supports visualizing model inference results during validation. To activate this function, please use the `--show` option or set `--show-dir` when launching training. This feature provides an effective way to analyze the model's performance on specific examples and make any necessary adjustments.

## Test your model

### Test with your PC

You can use `tools/test.py` to test a model on a single machine with a CPU and optionally a GPU.

Here is the full usage of the script:

```shell
python tools/test.py ${CONFIG_FILE} ${CHECKPOINT_FILE} [ARGS]
```

```{note}
By default, MMPose prefers GPU to CPU. If you want to test a model on CPU, please empty `CUDA_VISIBLE_DEVICES` or set it to -1 to make GPU invisible to the program.
```

```shell
CUDA_VISIBLE_DEVICES=-1 python tools/test.py ${CONFIG_FILE} ${CHECKPOINT_FILE} [ARGS]
```

| ARGS                                  | Description                                                                                                                                                         |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONFIG_FILE`                         | The path to the config file.                                                                                                                                        |
| `CHECKPOINT_FILE`                     | The path to the checkpoint file (It can be a http link, and you can find checkpoints [here](https://MMPose.readthedocs.io/en/latest/model_zoo.html)).               |
| `--work-dir WORK_DIR`                 | The directory to save the file containing evaluation metrics.                                                                                                       |
| `--out OUT`                           | The path to save the file containing evaluation metrics.                                                                                                            |
| `--dump DUMP`                         | The path to dump all outputs of the model for offline evaluation.                                                                                                   |
| `--cfg-options CFG_OPTIONS`           | Override some settings in the used config, the key-value pair in xxx=yyy format will be merged into the config file. If the value to be overwritten is a list, it should be of the form of either `key="[a,b]"` or `key=a,b`. The argument also allows nested list/tuple values, e.g. `key="[(a,b),(c,d)]"`. Note that quotation marks are necessary and that no white space is allowed. |
| `--show-dir SHOW_DIR`                 | The directory to save the result visualization images.                                                                                                              |
| `--show`                              | Visualize the prediction result in a window.                                                                                                                        |
| `--interval INTERVAL`                 | The interval of samples to visualize.                                                                                                                               |
| `--wait-time WAIT_TIME`               | The display time of every window (in seconds). Defaults to 1.                                                                                                       |
| `--launcher {none,pytorch,slurm,mpi}` | Options for job launcher.                                                                                                                                           |

### Test with multiple GPUs

We provide a shell script to start a multi-GPUs task with `torch.distributed.run` (torchrun).

```shell
bash ./tools/dist_test.sh ${CONFIG_FILE} ${CHECKPOINT_FILE} ${GPU_NUM} [PY_ARGS]
```

| ARGS              | Description                                                                                                                                           |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONFIG_FILE`     | The path to the config file.                                                                                                                          |
| `CHECKPOINT_FILE` | The path to the checkpoint file (It can be a http link, and you can find checkpoints [here](https://mmpose.readthedocs.io/en/latest/model_zoo.html)). |
| `GPU_NUM`         | The number of GPUs to be used.                                                                                                                        |
| `[PYARGS]`        | The other optional arguments of `tools/test.py`, see [here](#test-with-your-pc).                                                                      |

You can also specify extra arguments of the launcher by environment variables. For example, change the
communication port of the launcher to 29666 by the below command:

```shell
PORT=29666 bash ./tools/dist_test.sh ${CONFIG_FILE} ${CHECKPOINT_FILE} ${GPU_NUM} [PY_ARGS]
```

If you want to startup multiple test jobs and use different GPUs, you can launch them by specifying
different port and visible devices.

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash ./tools/dist_test.sh ${CONFIG_FILE1} ${CHECKPOINT_FILE} 4 [PY_ARGS]
CUDA_VISIBLE_DEVICES=4,5,6,7 PORT=29501 bash ./tools/dist_test.sh ${CONFIG_FILE2} ${CHECKPOINT_FILE} 4 [PY_ARGS]
```

### Test with multiple machines

#### Multiple machines in the same network

If you launch a test job with multiple machines connected with ethernet, you can run the following commands:

On the first machine:

```shell
NNODES=2 NODE_RANK=0 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_test.sh $CONFIG $CHECKPOINT_FILE $GPUS
```

On the second machine:

```shell
NNODES=2 NODE_RANK=1 PORT=$MASTER_PORT MASTER_ADDR=$MASTER_ADDR bash tools/dist_test.sh $CONFIG $CHECKPOINT_FILE $GPUS
```

Compared with multi-GPUs in a single machine, you need to specify some extra environment variables:

| ENV_VARS      | Description                                                                  |
| ------------- | ---------------------------------------------------------------------------- |
| `NNODES`      | The total number of machines.                                                |
| `NODE_RANK`   | The index of the local machine.                                              |
| `PORT`        | The communication port, it should be the same in all machines.               |
| `MASTER_ADDR` | The IP address of the master machine, it should be the same in all machines. |

Usually, it is slow if you do not have high-speed networking like InfiniBand.

#### Multiple machines managed with slurm

If you run MMPose on a cluster managed with [slurm](https://slurm.schedmd.com/), you can use the script `slurm_test.sh`.

```shell
[ENV_VARS] ./tools/slurm_test.sh ${PARTITION} ${JOB_NAME} ${CONFIG_FILE} ${CHECKPOINT_FILE} [PY_ARGS]
```

Here are the argument descriptions of the script.

| ARGS              | Description                                                                                                                                           |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PARTITION`       | The partition to use in your cluster.                                                                                                                 |
| `JOB_NAME`        | The name of your job, you can name it as you like.                                                                                                    |
| `CONFIG_FILE`     | The path to the config file.                                                                                                                          |
| `CHECKPOINT_FILE` | The path to the checkpoint file (It can be a http link, and you can find checkpoints [here](https://MMPose.readthedocs.io/en/latest/model_zoo.html)). |
| `[PYARGS]`        | The other optional arguments of `tools/test.py`, see [here](#test-with-your-pc).                                                                      |

Here are the environment variables that can be used to configure the slurm job.

| ENV_VARS        | Description                                                                                                |
| --------------- | ---------------------------------------------------------------------------------------------------------- |
| `GPUS`          | The total number of GPUs to be used. Defaults to 8.                                                        |
| `GPUS_PER_NODE` | The number of GPUs to be allocated per node. Defaults to 8.                                                |
| `CPUS_PER_TASK` | The number of CPUs to be allocated per task (Usually one GPU corresponds to one task). Defaults to 5.      |
| `SRUN_ARGS`     | The other arguments of `srun`. Available options can be found [here](https://slurm.schedmd.com/srun.html). |

## Custom Testing Features

### Test with Custom Metrics

If you're looking to assess models using unique metrics not already supported by MMPose, you'll need to code these metrics yourself and include them in your config file. For guidance on how to accomplish this, check out our [customized evaluation guide](https://mmpose.readthedocs.io/en/latest/advanced_guides/customize_evaluation.html).

### Evaluating Across Multiple Datasets

MMPose offers a handy tool known as `MultiDatasetEvaluator` for streamlined assessment across multiple datasets. Setting up this evaluator in your config file is a breeze. Below is a quick example demonstrating how to evaluate a model using both the COCO and AIC datasets:

```python
# Set up validation datasets
coco_val = dict(type='CocoDataset', ...)
aic_val = dict(type='AicDataset', ...)
val_dataset = dict(
        type='CombinedDataset',
        datasets=[coco_val, aic_val],
        pipeline=val_pipeline,
        ...)

# configurate the evaluator
val_evaluator = dict(
    type='MultiDatasetEvaluator',
    metrics=[  # metrics for each dataset
        dict(type='CocoMetric',
             ann_file='data/coco/annotations/person_keypoints_val2017.json'),
        dict(type='CocoMetric',
            ann_file='data/aic/annotations/aic_val.json',
            use_area=False,
            prefix='aic')
    ],
    # the number and order of datasets must align with metrics
    datasets=[coco_val, aic_val],
    )
```

Keep in mind that different datasets, like COCO and AIC, have various keypoint definitions. Yet, the model's output keypoints are standardized. This results in a discrepancy between the model outputs and the actual ground truth. To address this, you can employ `KeypointConverter` to align the keypoint configurations between different datasets. Here’s a full example that shows how to leverage `KeypointConverter` to align AIC keypoints with COCO keypoints:

```python
aic_to_coco_converter = dict(
            type='KeypointConverter',
            num_keypoints=17,
            mapping=[
                (0, 6),
                (1, 8),
                (2, 10),
                (3, 5),
                (4, 7),
                (5, 9),
                (6, 12),
                (7, 14),
                (8, 16),
                (9, 11),
                (10, 13),
                (11, 15),
            ])

# val datasets
coco_val = dict(
    type='CocoDataset',
    data_root='data/coco/',
    data_mode='topdown',
    ann_file='annotations/person_keypoints_val2017.json',
    bbox_file='data/coco/person_detection_results/'
    'COCO_val2017_detections_AP_H_56_person.json',
    data_prefix=dict(img='val2017/'),
    test_mode=True,
    pipeline=[],
)

aic_val = dict(
        type='AicDataset',
        data_root='data/aic/',
        data_mode=data_mode,
        ann_file='annotations/aic_val.json',
        data_prefix=dict(img='ai_challenger_keypoint_validation_20170911/'
                         'keypoint_validation_images_20170911/'),
        test_mode=True,
        pipeline=[],
    )

val_dataset = dict(
        type='CombinedDataset',
        metainfo=dict(from_file='configs/_base_/datasets/coco.py'),
        datasets=[coco_val, aic_val],
        pipeline=val_pipeline,
        test_mode=True,
    )

val_dataloader = dict(
    batch_size=32,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=val_dataset)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='MultiDatasetEvaluator',
    metrics=[
        dict(type='CocoMetric',
             ann_file=data_root + 'annotations/person_keypoints_val2017.json'),
        dict(type='CocoMetric',
            ann_file='data/aic/annotations/aic_val.json',
            use_area=False,
            gt_converter=aic_to_coco_converter,
            prefix='aic')
    ],
    datasets=val_dataset['datasets'],
    )

test_evaluator = val_evaluator
```

For further clarification on converting AIC keypoints to COCO keypoints, please consult [this guide](https://mmpose.readthedocs.io/en/latest/user_guides/mixed_datasets.html#merge-aic-into-coco).

### Evaluating Top-down Models with Custom Detector

To evaluate top-down models, you can use either ground truth or pre-detected bounding boxes. The `bbox_file` provides these boxes, generated by a specific detector. For instance, `COCO_val2017_detections_AP_H_56_person.json` contains bounding boxes for the COCO val2017 dataset, generated using a detector with a human AP of 56.4. To create your own `bbox_file` using a custom detector supported by MMDetection, run the following command:

```sh
python tools/misc/generate_bbox_file.py \
    ${DET_CONFIG} ${DET_WEIGHT} ${OUTPUT_FILE_NAME} \
    [--pose-config ${POSE_CONFIG}] \
    [--score-thr ${SCORE_THRESHOLD}] [--nms-thr ${NMS_THRESHOLD}]
```

Here, the `DET_CONFIG` and `DET_WEIGHT` initialize the detector. `POSE_CONFIG` specifies the test dataset requiring bounding box detection, while  `SCORE_THRESHOLD` and `NMS_THRESHOLD` arguments are used for bounding box filtering.
