# cyclosynth

Syntheize general single-qubit unitaries into Clifford+T and Clifford+√T gates.

Given a target gate and a tolerance ε, cyclosynth returns a circuit within diamond distance ε of the target:

- **Clifford+T** — gates `{H, S, T, X, Y, Z}`, with the *minimal T-count* at that ε.
- **Clifford+√T** — adds the Q = √T gate; typically ~20% cheaper than the Clifford+T circuit for the same target.

This code base implements the algorithm of [Morisaki et al.](https://arxiv.org/abs/2510.05816), and extends it to the Clifford+√T gate set.
Typical runtimes are about a half second at ε=`1e-10` (for Clifford+T).
The paper associated with this implementation and its performance synthesizing targets to the Clifford+√T gate set can be [found here](https://arxiv.org/abs/2609.16659).

## Install

Requires system `gmp`/`mpfr` and [maturin](https://www.maturin.rs/), which builds the Rust extension into the active Python environment:

```sh
brew install gmp mpfr     # macOS  (Debian: apt-get install libgmp-dev libmpfr-dev)
pip install maturin
maturin develop --release
```

## Usage

`synthesize_u3(theta, phi, lam, epsilon)` synthesizes a general single-qubit gate (the qiskit `U3` convention):

```python
import cyclosynth

r = cyclosynth.synthesize_u3(1.0472, 2.7577, 5.3947, 1e-10)

if r:                    # None if nothing was found within epsilon
    print(r.gates)       # gate string, e.g. "HTSHt..." — lowercase = dagger (t = T†)
    print(r.t_count)     # also .q_count, .cost, .lde
    print(r.distance)    # diamond distance to the target, < epsilon
```

Pass `sqrt_t=True` to synthesize over Clifford+√T instead:

```python
r = cyclosynth.synthesize_u3(1.0472, 2.7577, 5.3947, 1e-5, sqrt_t=True)
```

Notes:

- **Angles rather than matrices.** Targets are given by rotation angles — floats (radians) or exact-π strings (`"pi/64"`, `"3*pi/4"`, `"-2pi/3"`). Deep-ε synthesis needs more precision than an `f64` may carry.
- **Gate order.** In the gate string, the leftmost gate is the leftmost matrix factor: `"ABC"` means `A·B·C`.
- `synthesize_u1(lam, epsilon)` and `synthesize_u2(phi, lam, epsilon)` handle those gates as defined by the qiskit U-gate family.
- `synthesize_rz/rx/ry(theta, epsilon)` handle single-axis rotations.
- **Supported ε:** single-axis rotation targets (`u1`/`rz`/`rx`/`ry`) run Ross–Selinger-style synthesis. The allows for values of epsilon down to `1e-48`. Other targets targeting Clifford+T go to `1e-10` (warns and proceeds below but slow past `1e-12`). General rotations targeting Clifford+√T work to `1e-8`.

For repeated calls, construct one reusable instance:

```python
synth = cyclosynth.Synthesizer(epsilon=1e-5, sqrt_t=True)
r = synth.synthesize_u3(1.0472, 2.7577, 5.3947)
```

The `Synthesizer` constructor also exposes tuning knobs (`deadline_ms`, `q_cost`, …) for trading a little circuit cost for speed at deep ε. The defaults already minimize cost as far as my testing[...]

Runnable demos are in [`examples/`](examples/).

## Attribution

Algorithms follow arXiv:2510.05816 (core lattice synthesis) and
Ross–Selinger arXiv:1403.2975 (z-rotations). Portions of the Clifford+T
z-rotation route were derived from the MIT-licensed
[pygridsynth](https://github.com/quantum-programming/pygridsynth)
(see [THIRD_PARTY.md](THIRD_PARTY.md)).

## Usage (Rust)

The same API is available directly from the crate:

```rust
use cyclosynth::synthesis::{Synthesizer, angle::Angle};

let synth = Synthesizer::new(1e-5, /* sqrt_t = */ false);
let result = synth.synthesize_u3(Angle::Rad(1.0472), Angle::Rad(2.7577), Angle::Rad(5.3947)).unwrap();
println!("{}", result.gates.unwrap());
```

## Reproducing the paper

The data and numbers in arXiv:2609.16659 come from the scripts in [`scripts/`](scripts/). These commands rebuild the library and regenerates them:

```sh
scripts/reproduce_paper.sh                 # build, gather, print numbers
SKIP_GATHER=1 scripts/reproduce_paper.sh   # recompute from existing CSVs
```

Each step can also be run on its own:

| Step | Script | Produces | Paper |
| --- | --- | --- | --- |
| General targets | `gather_u3.py` | `scripts/data/u3.csv` | Tables 2, 3 and the cost fits |
| z-rotations | `gather_rz.py` | `scripts/data/rz.csv` | Sec. 5.3 (gridsynth check), Sec. 6 |
| Quoted numbers | `paper_numbers.py` | `paper_numbers.txt` | Tables 2, 3 and the text |
