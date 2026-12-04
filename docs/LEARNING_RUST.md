# Learning Rust through this simulator

This guide reads the code in the order that teaches Rust best, starting from Python. Each section names the file to open, the Rust ideas it shows, and a short exercise. The exercises build on each other; by the end you will have added real features to a working quantum simulator.

You need nothing installed except Rust itself:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # installs rustc and cargo
cargo test                                                        # build and run every test
cargo run --release -- run examples/bell.qasm --shots 1000        # run a circuit
cargo doc --open                                                  # browsable documentation of the code
```

Each command has a counterpart you already know:

| Python habit | Rust equivalent |
|---|---|
| `pip install`, `pyproject.toml` | `cargo add`, `Cargo.toml` |
| `pytest` | `cargo test` (tests sit next to the code, in `#[cfg(test)] mod tests`) |
| `ruff format`, `ruff check` | `cargo fmt`, `cargo clippy` |
| running a script | `cargo run --release -- <args>` (always use `--release` for speed: debug builds are 10–50× slower) |

---

## 1. Values, types and functions: `src/complex.rs`

Open `complex.rs` first. It is a complex-number type in about 100 lines.

- **`struct`** is a Python `@dataclass`. The fields have fixed types (`re: f64`) known at compile time.
- **`impl Complex { ... }`** holds the methods. `fn conj(self) -> Self` takes the value itself; `&self` borrows it read-only; `&mut self` borrows it to modify (see `add_assign`).
- **`#[derive(Clone, Copy, Debug, PartialEq, Default)]`** asks the compiler to write common code for you: copying, printing with `{:?}`, `==`, and a zero value.
- **Traits** are Rust's interfaces. `impl Add for Complex` is what makes `a + b` compile, like defining `__add__` in Python. `impl fmt::Display` is `__str__`.
- **The last expression of a block is its value.** `fn abs(self) -> f64 { self.norm_sqr().sqrt() }` has no `return` and no semicolon at the end.

**Exercise 1.** Add `impl Div for Complex` (division), with a test that `(z / w) * w ≈ z`. Run `cargo test complex` to run only that module's tests.

## 2. Ownership and borrowing: the idea that makes Rust different

Python has a garbage collector. Rust instead tracks at compile time who *owns* each value, and frees it when the owner goes out of scope. Three rules:

1. Every value has exactly one owner.
2. You can lend it out as many read-only references (`&T`) **or** one mutable reference (`&mut T`), but never both at once.
3. A reference cannot outlive the value it points to.

See them in `src/statevector.rs`:

- `StateVector` owns a `Vec<Complex>`, which owns heap memory. When the state goes out of scope, the memory is freed. There is no `free()` and no garbage collector.
- `fn amplitudes(&self) -> &[Complex]` lends a read-only view. Callers can read 2^n amplitudes without copying them, and the compiler stops them from modifying the vector.
- `fn apply_matrix(&mut self, ...)` needs exclusive access, because it changes the amplitudes.
- `StateVector` derives `Clone` but **not** `Copy`. Copying 2^n amplitudes must be an explicit `.clone()`, never an accident. `Complex` is small, so it is `Copy`.

Rule 2 is what makes multithreading safe (section 6). It also explains the one error you will see most often, *"cannot borrow as mutable because it is also borrowed as immutable"*. Its fix is in `for_each_pair`: `chunk.split_at_mut(stride)` cuts one mutable slice into two halves that provably do not overlap, so both can be mutated at once.

**Exercise 2.** In a test, try to keep `let a = s.amplitudes();` alive while calling `s.apply_gate(...)`, then print `a[0]`. Read the compiler's error message, which is usually very good, and explain in one sentence why Rust refuses.

## 3. Enums and pattern matching: `src/gates.rs`

- `enum Gate { H, X, ..., Rz(f64), U(f64, f64, f64) }` is a *sum type*: each variant can carry its own data. Python needs a class hierarchy, or a tuple plus a string tag, for this.
- `match *self { Gate::H => ..., Gate::Rz(t) => ... }` takes the value apart. The compiler checks that **every** variant is handled. Add a variant and every incomplete `match` in the project becomes a compile error that points at the exact line to update.
- **`Option<T>`** replaces `None`-or-value. It is either `Some(x)` or `None`, and you cannot use the value without first handling the `None` case. `as_clifford` returns `Option<Vec<CliffordOp>>`: a decomposition if the gate is Clifford, `None` if it is not.
- **The `?` operator** on an `Option` means "if this is `None`, return `None` from the whole function now". Look at the `Gate::U` branch of `as_clifford`.

**Exercise 3.** Add a gate `Gate::SXdg` (the inverse of √X). You need its matrix, its name, and its Clifford decomposition (hint: H, S†, H). Then add it to the QASM parser as `sxdg` (section 5) and to the `every_gate_is_unitary` test. Let the compiler's errors guide you to every place that needs a change.

## 4. Vectors, slices, iterators and closures: `src/statevector.rs`

- `Vec<T>` is a growable array, like a Python `list` but holding one type. `&[T]` is a *slice*, a borrowed view of part or all of one.
- Iterators replace most loops: `self.amps.iter().map(|a| a.norm_sqr()).sum()` is the Rust form of `sum(abs(a)**2 for a in amps)`, and it compiles to the same machine code as a hand-written loop.
- `|a| a.norm_sqr()` is a *closure*, Rust's `lambda`. Closures can capture variables from their surroundings. `move |_, a0, a1| ...` in `apply_matrix` copies the matrix `m` into the closure.
- **Generics.** `fn for_each_pair<F>(&mut self, target: usize, f: F) where F: Fn(...) + Sync + Send` accepts any closure with the right shape. The compiler makes a specialised copy for each closure it is called with, so passing a function costs nothing.

**How a gate is applied.** A gate on qubit q mixes the amplitudes whose indices differ only in bit q. In blocks of 2^(q+1) entries, the first half of each block has bit q = 0 and the second half has the partners. So the code is: cut into blocks, split each block in half, and walk the two halves together. The diagram is in the module documentation.

**Exercise 4.** Add `fn expectation_z(&self, q: usize) -> f64` (⟨Z_q⟩ = P(0) − P(1)) using one iterator chain, without a `for` loop. Test it on |0⟩, |1⟩ and |+⟩.

**Exercise 5.** Add a three-qubit Toffoli gate (CCX) as `fn ccx(&mut self, c1, c2, target)`, using `for_each_pair` and a condition on both control bits. Test it on all 8 basis states.

## 5. Errors without exceptions: `src/qasm.rs`

Rust has no exceptions. A function that can fail returns `Result<T, E>`, which is either `Ok(value)` or `Err(error)`. The caller must deal with it, because the value cannot be used without handling the error case.

- `pub fn parse(source: &str) -> Result<Circuit, QasmError>`: the type signature tells you the function can fail and how.
- `?` after a `Result` means "if this is an error, return it from this function now". `let tokens = lex(source)?;` replaces a `try`/`except` that re-raises.
- `QasmError` implements `Display` (for the message) and `std::error::Error`. In `main.rs`, any error type converts into `Box<dyn Error>`, so I/O errors, number-parsing errors and QASM errors all flow through the same `?`.
- `let Some(reg) = ... else { return ...; };` binds a value or leaves the function. It is a clean way to say "this must exist".

The parser itself is a classic *recursive-descent* parser, the same technique real compilers use:
1. `lex` turns text into tokens.
2. `statement`, `gate_call` and `arg` turn tokens into instructions.
3. `expr`, `term` and `factor` evaluate parameters such as `-pi/4` with the right operator precedence.

**Exercise 6.** Support the `sqrt(...)`, `sin(...)` and `cos(...)` functions in parameter expressions (in `factor`). Add tests that check both the values and an error for an unknown function.

**Exercise 7.** Support `reset q[0];`. Add an `Instruction::Reset { qubit }`. For the state vector, measure the qubit and apply X if the result was 1. For the tableau, do the same with the stabilizer measurement. Every `match` on `Instruction` will tell you where else to add a branch.

## 6. Fearless concurrency: `rayon` in `src/statevector.rs`

From 18 qubits up, gates run on all CPU cores (below that, starting threads costs more than it saves):

```rust
self.amps.par_chunks_mut(block).enumerate().for_each(kernel);
```

`par_chunks_mut` is `chunks_mut` with the work spread over a thread pool. The borrow rules from section 2 are what make this safe. Each thread gets a `&mut` to a *different* chunk, and the compiler proves at compile time that no two threads write to the same amplitude. A data race, the classic multithreading bug, cannot compile.

When the gate acts on one of the top qubits there are only one or two huge blocks, so the code parallelises *inside* the block instead (`lo.par_iter_mut().zip(hi.par_iter_mut())`). The test `parallel_paths_match_serial` checks both paths against a single-threaded run.

**Exercise 8.** Run `qsim state` on a 22-qubit circuit with `--threads 1`, 2, 4 and 8, and plot the speed-up. Why does it stop growing before 8? Hint: count the bytes moved per gate and compare with your machine's memory bandwidth.

## 7. Bit tricks: the stabilizer tableau in `src/stabilizer.rs`

The stabilizer simulator stores Pauli operators as bits, 64 qubits per `u64`, and multiplies them with `&`, `|`, `^` and `count_ones()`, which is a single CPU instruction. Things to notice:

- `n.div_ceil(64)`: integer division, rounded up.
- `1u64 << (q % 64)`: a mask with one bit set.
- `debug_assert!`: a check that runs in `cargo test` and debug builds, but is removed from `--release` builds.
- `rowsum` computes the sign of a product of Pauli strings. It is the trickiest function in the project, and the comment walks through it.

A bug found while writing this, with an instructive cause: the published algorithm multiplies a row into *every* other row with an X on the measured qubit, including its partner destabilizer, which anticommutes with it. That product has an imaginary phase, and the `debug_assert!` caught it immediately. The paper does not care, because that row is overwritten on the next line. The fix was to skip it. Without the assertion, the bug would have been silent.

**Exercise 9.** Add `fn expectation_pauli(&self, pauli: &str) -> Option<i8>` that returns +1 or −1 if the Pauli string (such as `"XXI"`) is, up to sign, a product of stabilizers, and `None` (expectation 0) if it is not. Test it on a Bell pair: XX → +1, ZZ → +1, XZ → None.

## 8. Modules, crates and tests

- `src/lib.rs` declares the modules (`pub mod gates;` includes `src/gates.rs`), and `src/main.rs` is a separate program that *uses* the library (`use qsim::...`). The split lets you test the library thoroughly while the program stays a thin layer of argument parsing.
- `pub` makes an item visible outside its module. Fields without `pub`, such as `StateVector::amps`, can only be changed through the methods. This is how the type guarantees, for example, that the length is always 2^n.
- There are three kinds of tests: unit tests inside each file, integration tests in `tests/` (which can only use the public API), and the example in the documentation of `lib.rs`, which `cargo test` compiles and runs, so it can never go stale.

**Exercise 10 (a bigger one).** Implement *gate fusion*, one of the main optimisations in Qiskit Aer (see the benchmarks in the README: without it, Aer is slower than this simulator). Merge runs of consecutive single-qubit gates on the same qubit into one 2×2 matrix before simulating, using `gates::matmul`. Add it as a pass `fn fuse(circuit: &Circuit) -> Circuit`, then show with a test that it does not change the final state and with `qsim state` that it is faster.

## Where to go next

- *The Rust Programming Language* ("the book"), free at doc.rust-lang.org/book. Chapters 4 (ownership), 6 (enums), 9 (errors), 13 (closures and iterators) and 16 (concurrency) match sections 2–6 above.
- *Rust by Example*, at doc.rust-lang.org/rust-by-example, has short runnable snippets for each concept.
- Rustlings (github.com/rust-lang/rustlings): small exercises that the compiler checks for you.
