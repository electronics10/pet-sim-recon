# Building MCGPU-PET

```bash
pixi run build-mcgpu
```

This runs `scripts/build_mcgpu.sh`, which:

1. clones MCGPU-PET (https://github.com/DIDSR/MCGPU-PET) into `external/MCGPU-PET/` and checks out the
   pinned commit `1ae73df`;
2. clones NVIDIA's cuda-samples at tag `v12.0` into `external/cuda-samples/`, for the two headers
   MCGPU-PET includes: `helper_functions.h` and `helper_cuda.h`;
3. unpacks upstream's material files into `external/mcgpu-materials/` (`docs/materials.md`);
4. compiles `external/MCGPU-PET/MCGPU-PET.x` for the GPUs of this machine.

`external/` is git-ignored. Running the script again doesn't download again, and always builds the pinned
commit.

## Before you build

Three things come from the system, not from pixi:

| Need | Ubuntu package | Why |
| --- | --- | --- |
| NVIDIA driver, with `nvidia-smi` | `nvidia-driver-…` | runs the GPU; `nvidia-smi` tells the script which GPU to build for |
| `nvcc` 12.x | `nvidia-cuda-toolkit` | compiles the CUDA code; the pixi environment has no `nvcc` |
| zlib headers | `zlib1g-dev` | MCGPU-PET reads gzipped files through zlib |

## Which GPU it builds for

By default the script builds for every GPU model that `nvidia-smi` lists, one `-gencode` flag per compute
capability, all in one binary. To choose instead, give the compute capabilities without the dot:

```bash
MCGPU_ARCH=61 pixi run build-mcgpu         # GTX 1080 Ti only
MCGPU_ARCH="61 75" pixi run build-mcgpu    # one binary for the GTX 1080 Ti and the TITAN RTX
```

A GPU's compute capability: `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`. A binary runs only on
the architectures it was built for.

## Why the flags look like this

The flags are those of the upstream `Makefile`:

- `-DUSING_CUDA -O3 -use_fast_math -m64`;
- `-lcudart -lm -lz`.

Three changes:

- The architecture comes from the machine (above). The Makefile fixes `compute_75`, and names `compute_61` as an
  example of another choice (`Makefile` line 8).
- The Makefile's include and library paths assume `/usr/local/cuda`, which the Ubuntu package doesn't use. The
  script passes only the cuda-samples include path, and `nvcc` finds CUDA itself.
- `--ptxas-options=-v` is dropped. It only prints register usage.

## cuda-samples version

The tag stays at `v12.0` for any `nvcc` 12. Up to `v12.4`, the headers MCGPU-PET uses differ in one place: two
table entries for Ada GPUs (compute capability 8.9) in `helper_cuda.h`. They feed `_ConvertSMVer2Cores`, which
MCGPU-PET doesn't call (its one use is commented out, `MCGPU-PET.cu` line 1981). Checked 2026-12-11.

## Compiler

Each `nvcc` supports only some `gcc` versions. Ubuntu's package handles this: its `nvcc.profile` puts
`/usr/lib/nvidia-cuda-toolkit/bin` first on nvcc's PATH, and the `gcc` there picks the newest supported version
installed. So no extra flag is needed. Seen so far: `nvcc` 12.0 with `gcc-12`, `nvcc` 12.4 with `gcc-13`.

Compilation prints 10 warnings: C++17 no longer allows the `register` keyword, which upstream's host code uses.
They are expected.

## Is the build correct?

### Why a fixed seed gives fixed results

Read in MCGPU-PET at commit `1ae73df`:

- **Grid.** One CUDA block per voxel, with the threads per block from the `.in` file (the toolkit writes 32).
  `MCGPU-PET.cu` lines 452–458. The GPU's number of multiprocessors is not used.
- **Random numbers.** Each thread starts its RANECU generator from the seed and its own thread id
  (`MCGPU-PET_kernel.cu` lines 251–253 and 925–977).
- **Independent threads.** Each thread draws decay times until its own time budget is spent (kernel lines
  259–288). It never waits for another thread.
- **Tallies.** Integer `atomicAdd` (kernel lines 1808–1825), so the order of the additions doesn't matter.

So with a fixed seed, the output depends on the code and on floating-point rounding only.

Rounding can differ between builds. `-use_fast_math` uses approximate hardware instructions for division,
square roots, exp and log. Their bits are not guaranteed to be the same on another architecture or with another
compiler. And a Monte Carlo history is chaotic: if one rounding difference flips one comparison, that thread uses a
different number of random numbers, and all of its later histories change. So another build either matches **byte
for byte**, or differs **at the level of Poisson noise**. It is never slightly off. A difference of the second
kind doesn't mean the build is wrong; only known answers can judge it.

### The check

After a change of GPU, driver, compiler or pinned commit:

1. **Determinism.** Two runs of upstream's sample with the same seed, on that machine, are byte-identical.
2. **Known answers.** `tests/test_point_source.py` and `tests/test_cylinder.py` pass (`pixi run test`). They
   compare the simulator with the system model and with hand-worked geometry, so they hold on any GPU.
3. **Cross-check, optional.** Compare with the TITAN RTX reference in `data/build-check/new/`. Byte-identical is
   a bonus; otherwise the totals agree within Poisson noise.

The sample is upstream's `sample_simulation` (9 cm water cube, 1 s), with two changes:

- the seed is set to 12345, because 0 means "seed from the clock";
- the report mode is set to 2, sinogram only, because the phase-space file lists events in GPU arrival order, which
  varies between runs.

```bash
mkdir -p data/build-check-<gpu>
for run in 1 2; do
    dir=data/build-check-<gpu>/run-$run
    cp -r external/MCGPU-PET/sample_simulation "$dir"
    sed -i '12s/^0 /12345 /; 30s/^ 0 / 2 /' "$dir/MCGPU-PET.in"    # seed 12345; report sinogram only
    (cd "$dir" && ../../../external/MCGPU-PET/MCGPU-PET.x MCGPU-PET.in > MCGPU-PET.out 2>&1)
done
```

Compare `sinogram_Trues`, `sinogram_Scatter`, `image_Trues`, `image_Scatter` (decompressed, e.g.
`cmp <(zcat a.raw.gz) <(zcat b.raw.gz)`) and `Energy_Sinogram_Spectrum.dat`.

### Record

| Date | GPU | nvcc | Determinism | Against the reference | Known-answer tests |
| --- | --- | --- | --- | --- | --- |
| 2026-11-16 | TITAN RTX (7.5) | 12.0 | — | is the reference; byte-identical to the prototypes' binary | pass (written later, in #19 and #21) |
| 2026-12-11 | GTX 1080 Ti (6.1) | 12.4 | byte-identical | byte-identical | binning tests pass; count and cylinder tests wait for #33 |

The reference (`data/build-check/new/`) is this toolkit's build on the TITAN RTX. `data/build-check/prototype/`
holds the same run with the binary the prototypes used (`mcgpu-pet-wrapper/mcgpu_pet_wrapper/MCGPU-PET.x`).
Both simulated 23,866 histories, with these totals:

| Output | Total counts | Nonzero bins |
| --- | --- | --- |
| `sinogram_Trues` | 3,734 | 3,733 |
| `sinogram_Scatter` | 734 | 734 |

The GTX 1080 Ti runs are in `data/build-check-gtx1080ti/`. All runs are outside git, in `data/`.
