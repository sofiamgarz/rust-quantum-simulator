//! The `qsim` command-line program.
//!
//! ```text
//! qsim run   circuit.qasm [--shots N] [--backend statevector|stabilizer] [--seed S] [--threads T]
//! qsim state circuit.qasm --out amplitudes.bin [--threads T]
//! ```
//!
//! `run` prints measurement counts as JSON. `state` writes the final state
//! vector as raw little-endian (re, im) f64 pairs, the layout of numpy's
//! `complex128`, so Python can read it with `np.fromfile(path, np.complex128)`.
//! Both print the simulation time (excluding parsing and I/O) as JSON, so that
//! benchmarks compare simulation and nothing else.
//!
//! Arguments are parsed by hand to show how it works; real programs would use
//! the `clap` crate.

use qsim::circuit::{final_state, run_stabilizer, run_statevector};
use qsim::qasm;
use qsim::rng::SplitMix64;
use std::error::Error;
use std::io::Write;
use std::time::Instant;

/// Options shared by the subcommands. `Option<T>` marks the ones with no default.
struct Options {
    file: String,
    shots: usize,
    backend: String,
    seed: Option<u64>,
    threads: Option<usize>,
    out: Option<String>,
}

/// Parse `--flag value` pairs after the file name.
fn parse_options(args: &[String]) -> Result<Options, Box<dyn Error>> {
    // `Box<dyn Error>` holds *any* error type: `?` converts parse errors,
    // I/O errors and our own QasmError into it automatically.
    let file = args.first().ok_or("missing circuit file")?.clone();
    let mut opts = Options {
        file,
        shots: 1024,
        backend: "statevector".into(),
        seed: None,
        threads: None,
        out: None,
    };
    let mut i = 1;
    while i < args.len() {
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("{} needs a value", args[i]))?;
        match args[i].as_str() {
            "--shots" => opts.shots = value.parse()?,
            "--backend" => opts.backend = value.clone(),
            "--seed" => opts.seed = Some(value.parse()?),
            "--threads" => opts.threads = Some(value.parse()?),
            "--out" => opts.out = Some(value.clone()),
            other => return Err(format!("unknown option {other}").into()),
        }
        i += 2;
    }
    Ok(opts)
}

fn run(opts: &Options) -> Result<(), Box<dyn Error>> {
    let source = std::fs::read_to_string(&opts.file)?;
    let circuit = qasm::parse(&source)?;
    let mut rng = match opts.seed {
        Some(s) => SplitMix64::new(s),
        None => SplitMix64::from_time(),
    };
    let start = Instant::now();
    let counts = match opts.backend.as_str() {
        "statevector" => run_statevector(&circuit, opts.shots, &mut rng),
        "stabilizer" => run_stabilizer(&circuit, opts.shots, &mut rng)?,
        other => return Err(format!("unknown backend '{other}'").into()),
    };
    let seconds = start.elapsed().as_secs_f64();
    // Build the JSON by hand: {"counts": {"00": 512, ...}, "seconds": ...}
    let body: Vec<String> = counts
        .iter()
        .map(|(k, v)| format!("\"{k}\": {v}"))
        .collect();
    println!(
        "{{\"backend\": \"{}\", \"qubits\": {}, \"gates\": {}, \"shots\": {}, \"seconds\": {seconds:.6}, \"counts\": {{{}}}}}",
        opts.backend,
        circuit.num_qubits,
        circuit.gate_count(),
        opts.shots,
        body.join(", ")
    );
    Ok(())
}

fn state(opts: &Options) -> Result<(), Box<dyn Error>> {
    let source = std::fs::read_to_string(&opts.file)?;
    let circuit = qasm::parse(&source)?;
    let start = Instant::now();
    let psi = final_state(&circuit);
    let seconds = start.elapsed().as_secs_f64();
    if let Some(path) = &opts.out {
        // A BufWriter batches many small writes into few system calls.
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        for a in psi.amplitudes() {
            w.write_all(&a.re.to_le_bytes())?;
            w.write_all(&a.im.to_le_bytes())?;
        }
    }
    println!(
        "{{\"qubits\": {}, \"gates\": {}, \"threads\": {}, \"seconds\": {seconds:.6}}}",
        circuit.num_qubits,
        circuit.gate_count(),
        rayon::current_num_threads()
    );
    Ok(())
}

const USAGE: &str = "usage:
  qsim run   <circuit.qasm> [--shots N] [--backend statevector|stabilizer] [--seed S] [--threads T]
  qsim state <circuit.qasm> --out <amplitudes.bin> [--threads T]";

fn main() {
    // `std::env::args()` yields the program name first; skip it.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some(cmd @ ("run" | "state")) => parse_options(&args[1..]).and_then(|opts| {
            if let Some(t) = opts.threads {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build_global()?;
            }
            if cmd == "run" {
                run(&opts)
            } else {
                state(&opts)
            }
        }),
        _ => Err(USAGE.into()),
    };
    // Errors end the program with a message and exit code 1, never a panic trace.
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
