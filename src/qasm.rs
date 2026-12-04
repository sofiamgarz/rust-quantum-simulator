//! A parser for the common subset of OpenQASM 2.0.
//!
//! This makes the simulator usable from any tool that writes OpenQASM (Qiskit's
//! `qasm2.dumps`, for one), which is how the benchmarks feed it the same
//! circuits as Qiskit Aer.
//!
//! Supported: `OPENQASM 2.0;`, `include "...";`, `qreg`, `creg`, `barrier`,
//! `measure`, and the gates h x y z s sdg t tdg sx id rx ry rz p u1 u2 u3 u U
//! cx CX cz swap cp cu1, with parameter expressions such as `-pi/4` or `0.5*pi`.
//! Unsupported (reported as errors): custom `gate` definitions, `if`, `reset`,
//! `opaque`.
//!
//! The parser is written in two stages, the classic structure of a compiler front end:
//! 1. a *lexer* turns text into tokens (`qreg`, `q`, `[`, `3`, `]`, `;`, ...),
//! 2. a *recursive-descent parser* turns tokens into `Instruction`s.
//!
//! Errors use `Result<T, QasmError>`: every function that can fail says so in
//! its return type, and the `?` operator passes errors up to the caller.

use crate::circuit::{Circuit, Instruction};
use crate::gates::{Gate, PI_CONST};
use std::fmt;

/// An error with the line it happened on.
#[derive(Debug, Clone, PartialEq)]
pub struct QasmError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for QasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

// Implementing `std::error::Error` lets QasmError work with `Box<dyn Error>` in main.
impl std::error::Error for QasmError {}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Number(f64),
    Str(String),
    Symbol(char),
    Arrow, // ->
}

/// A token and the line it came from.
#[derive(Debug, Clone)]
struct Spanned {
    token: Token,
    line: usize,
}

fn lex(source: &str) -> Result<Vec<Spanned>, QasmError> {
    let mut tokens = Vec::new();
    for (line_no, line) in source.lines().enumerate() {
        let line_no = line_no + 1;
        // drop `// comments`: `split` returns an iterator; `next()` is the text before
        let code = line.split("//").next().unwrap_or("");
        // `peekable` lets us look at the next char without consuming it
        let mut chars = code.chars().peekable();
        while let Some(&ch) = chars.peek() {
            if ch.is_whitespace() {
                chars.next();
            } else if ch.is_ascii_alphabetic() || ch == '_' {
                let mut s = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        s.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push(Spanned {
                    token: Token::Ident(s),
                    line: line_no,
                });
            } else if ch.is_ascii_digit() || ch == '.' {
                let mut s = String::new();
                while let Some(&c) = chars.peek() {
                    // digits, a decimal point, and exponents like 1e-3
                    let exponent_sign = (c == '-' || c == '+') && s.ends_with(['e', 'E']);
                    if c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || exponent_sign {
                        s.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                // `map_err` converts the standard library's parse error into ours
                let value = s.parse::<f64>().map_err(|_| QasmError {
                    line: line_no,
                    message: format!("bad number '{s}'"),
                })?;
                tokens.push(Spanned {
                    token: Token::Number(value),
                    line: line_no,
                });
            } else if ch == '"' {
                chars.next();
                let s: String = chars.by_ref().take_while(|&c| c != '"').collect();
                tokens.push(Spanned {
                    token: Token::Str(s),
                    line: line_no,
                });
            } else if ch == '-' {
                chars.next();
                if chars.peek() == Some(&'>') {
                    chars.next();
                    tokens.push(Spanned {
                        token: Token::Arrow,
                        line: line_no,
                    });
                } else {
                    tokens.push(Spanned {
                        token: Token::Symbol('-'),
                        line: line_no,
                    });
                }
            } else if "[](){};,+*/^".contains(ch) {
                chars.next();
                tokens.push(Spanned {
                    token: Token::Symbol(ch),
                    line: line_no,
                });
            } else {
                return Err(QasmError {
                    line: line_no,
                    message: format!("unexpected character '{ch}'"),
                });
            }
        }
    }
    Ok(tokens)
}

/// A register: its name, where its qubits start in the global numbering, and its size.
struct Register {
    name: String,
    offset: usize,
    size: usize,
}

/// A gate argument: one qubit, or a whole register (broadcast).
enum Arg {
    One(usize),
    All(Vec<usize>),
}

struct Parser {
    tokens: Vec<Spanned>,
    pos: usize,
    qregs: Vec<Register>,
    cregs: Vec<Register>,
}

impl Parser {
    fn line(&self) -> usize {
        self.tokens
            .get(self.pos)
            .or(self.tokens.last())
            .map_or(0, |t| t.line)
    }

    fn error<T>(&self, message: impl Into<String>) -> Result<T, QasmError> {
        Err(QasmError {
            line: self.line(),
            message: message.into(),
        })
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|s| &s.token)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos).map(|s| s.token.clone());
        self.pos += 1;
        t
    }

    fn expect_symbol(&mut self, c: char) -> Result<(), QasmError> {
        match self.next() {
            Some(Token::Symbol(s)) if s == c => Ok(()),
            other => self.error(format!("expected '{c}', found {other:?}")),
        }
    }

    fn ident(&mut self) -> Result<String, QasmError> {
        match self.next() {
            Some(Token::Ident(s)) => Ok(s),
            other => self.error(format!("expected a name, found {other:?}")),
        }
    }

    fn integer(&mut self) -> Result<usize, QasmError> {
        match self.next() {
            Some(Token::Number(v)) if v >= 0.0 && v.fract() == 0.0 => Ok(v as usize),
            other => self.error(format!("expected a non-negative integer, found {other:?}")),
        }
    }

    // --- parameter expressions: expr := term (('+'|'-') term)* ---------------------------

    fn expr(&mut self) -> Result<f64, QasmError> {
        let mut value = self.term()?;
        loop {
            match self.peek() {
                Some(Token::Symbol('+')) => {
                    self.next();
                    value += self.term()?;
                }
                Some(Token::Symbol('-')) => {
                    self.next();
                    value -= self.term()?;
                }
                _ => return Ok(value),
            }
        }
    }

    /// term := factor (('*'|'/') factor)*
    fn term(&mut self) -> Result<f64, QasmError> {
        let mut value = self.factor()?;
        loop {
            match self.peek() {
                Some(Token::Symbol('*')) => {
                    self.next();
                    value *= self.factor()?;
                }
                Some(Token::Symbol('/')) => {
                    self.next();
                    value /= self.factor()?;
                }
                _ => return Ok(value),
            }
        }
    }

    /// factor := '-' factor | number | 'pi' | '(' expr ')'
    fn factor(&mut self) -> Result<f64, QasmError> {
        match self.next() {
            Some(Token::Symbol('-')) => Ok(-self.factor()?),
            Some(Token::Number(v)) => Ok(v),
            Some(Token::Ident(s)) if s == "pi" => Ok(PI_CONST),
            Some(Token::Symbol('(')) => {
                let v = self.expr()?;
                self.expect_symbol(')')?;
                Ok(v)
            }
            other => self.error(format!("expected a number, found {other:?}")),
        }
    }

    // --- registers and arguments ----------------------------------------------------------

    fn declare(&mut self, quantum: bool) -> Result<(), QasmError> {
        let name = self.ident()?;
        self.expect_symbol('[')?;
        let size = self.integer()?;
        self.expect_symbol(']')?;
        self.expect_symbol(';')?;
        let regs = if quantum {
            &mut self.qregs
        } else {
            &mut self.cregs
        };
        let offset = regs.iter().map(|r| r.size).sum();
        regs.push(Register { name, offset, size });
        Ok(())
    }

    fn arg(&mut self, quantum: bool) -> Result<Arg, QasmError> {
        let name = self.ident()?;
        let regs = if quantum { &self.qregs } else { &self.cregs };
        let Some(reg) = regs.iter().find(|r| r.name == name) else {
            // `let ... else` binds on success and must diverge (return) otherwise
            return self.error(format!("unknown register '{name}'"));
        };
        let (offset, size) = (reg.offset, reg.size);
        if self.peek() == Some(&Token::Symbol('[')) {
            self.next();
            let i = self.integer()?;
            self.expect_symbol(']')?;
            if i >= size {
                return self.error(format!("index {i} out of range for {name}[{size}]"));
            }
            Ok(Arg::One(offset + i))
        } else {
            Ok(Arg::All((offset..offset + size).collect()))
        }
    }

    /// Expand broadcast arguments: `h q;` means h on every qubit of q.
    fn broadcast(&self, args: &[Arg]) -> Result<Vec<Vec<usize>>, QasmError> {
        let width = args
            .iter()
            .filter_map(|a| match a {
                Arg::All(v) => Some(v.len()),
                Arg::One(_) => None,
            })
            .max();
        let Some(width) = width else {
            return Ok(vec![
                args.iter()
                    .map(|a| if let Arg::One(q) = a { *q } else { 0 })
                    .collect(),
            ]);
        };
        (0..width)
            .map(|k| {
                args.iter()
                    .map(|a| match a {
                        Arg::One(q) => Ok(*q),
                        Arg::All(v) if v.len() == width => Ok(v[k]),
                        Arg::All(_) => self.error("registers of different sizes"),
                    })
                    .collect() // collecting Results: stops at the first Err
            })
            .collect()
    }

    // --- statements ---------------------------------------------------------------------------

    fn statement(&mut self, out: &mut Vec<Instruction>) -> Result<(), QasmError> {
        let name = self.ident()?;
        match name.as_str() {
            "OPENQASM" => {
                self.next(); // the version number
                self.expect_symbol(';')
            }
            "include" => {
                self.next(); // the file name
                self.expect_symbol(';')
            }
            "qreg" => self.declare(true),
            "creg" => self.declare(false),
            "barrier" => {
                while self.next() != Some(Token::Symbol(';')) {
                    if self.peek().is_none() {
                        return self.error("missing ';'");
                    }
                }
                out.push(Instruction::Barrier);
                Ok(())
            }
            "measure" => {
                let q = self.arg(true)?;
                match self.next() {
                    Some(Token::Arrow) => {}
                    _ => return self.error("expected '->'"),
                }
                let c = self.arg(false)?;
                self.expect_symbol(';')?;
                for pair in self.broadcast(&[q, c])? {
                    out.push(Instruction::Measure {
                        qubit: pair[0],
                        clbit: pair[1],
                    });
                }
                Ok(())
            }
            "gate" | "opaque" | "if" | "reset" => {
                self.error(format!("'{name}' is not supported by this simulator"))
            }
            _ => self.gate_call(&name, out),
        }
    }

    fn gate_call(&mut self, name: &str, out: &mut Vec<Instruction>) -> Result<(), QasmError> {
        let mut params = Vec::new();
        if self.peek() == Some(&Token::Symbol('(')) {
            self.next();
            loop {
                params.push(self.expr()?);
                match self.next() {
                    Some(Token::Symbol(',')) => continue,
                    Some(Token::Symbol(')')) => break,
                    other => return self.error(format!("expected ',' or ')', found {other:?}")),
                }
            }
        }
        let mut args = vec![self.arg(true)?];
        while self.peek() == Some(&Token::Symbol(',')) {
            self.next();
            args.push(self.arg(true)?);
        }
        self.expect_symbol(';')?;

        // a closure that checks the parameter count, used below
        let need = |n: usize| -> Result<(), QasmError> {
            if params.len() == n {
                Ok(())
            } else {
                Err(QasmError {
                    line: self.line(),
                    message: format!("{name} takes {n} parameter(s), got {}", params.len()),
                })
            }
        };
        let p = |i: usize| params[i];

        let single: Option<Gate> = match name {
            "h" => Some(Gate::H),
            "x" => Some(Gate::X),
            "y" => Some(Gate::Y),
            "z" => Some(Gate::Z),
            "s" => Some(Gate::S),
            "sdg" => Some(Gate::Sdg),
            "t" => Some(Gate::T),
            "tdg" => Some(Gate::Tdg),
            "sx" => Some(Gate::SX),
            "id" => None,
            "rx" | "ry" | "rz" | "p" | "u1" => {
                need(1)?;
                Some(match name {
                    "rx" => Gate::Rx(p(0)),
                    "ry" => Gate::Ry(p(0)),
                    "rz" => Gate::Rz(p(0)),
                    _ => Gate::Phase(p(0)),
                })
            }
            "u2" => {
                need(2)?;
                Some(Gate::U(PI_CONST / 2.0, p(0), p(1)))
            }
            "u3" | "u" | "U" => {
                need(3)?;
                Some(Gate::U(p(0), p(1), p(2)))
            }
            _ => None,
        };
        let groups = self.broadcast(&args)?;
        for qs in groups {
            let inst = match (name, qs.as_slice()) {
                ("id", [_]) => continue,
                (_, [q]) if single.is_some() => Instruction::Single {
                    gate: single.unwrap(),
                    qubit: *q,
                },
                ("cx" | "CX", [a, b]) => Instruction::CX {
                    control: *a,
                    target: *b,
                },
                ("cz", [a, b]) => Instruction::CZ { a: *a, b: *b },
                ("swap", [a, b]) => Instruction::Swap { a: *a, b: *b },
                ("cp" | "cu1", [a, b]) => {
                    need(1)?;
                    Instruction::CPhase {
                        a: *a,
                        b: *b,
                        lambda: p(0),
                    }
                }
                _ => return self.error(format!("unknown gate '{name}' on {} qubit(s)", qs.len())),
            };
            if let Some(&q) = qs
                .iter()
                .find(|&&q| qs.iter().filter(|&&r| r == q).count() > 1)
            {
                return self.error(format!("qubit {q} used twice in '{name}'"));
            }
            out.push(inst);
        }
        Ok(())
    }
}

/// Parse OpenQASM 2.0 source into a `Circuit`.
pub fn parse(source: &str) -> Result<Circuit, QasmError> {
    let mut p = Parser {
        tokens: lex(source)?,
        pos: 0,
        qregs: Vec::new(),
        cregs: Vec::new(),
    };
    let mut instructions = Vec::new();
    while p.peek().is_some() {
        p.statement(&mut instructions)?;
    }
    Ok(Circuit {
        num_qubits: p.qregs.iter().map(|r| r.size).sum(),
        num_clbits: p.cregs.iter().map(|r| r.size).sum(),
        instructions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_bell_circuit() {
        let src = r#"
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[2];
            h q[0];          // comment
            cx q[0],q[1];
            measure q -> c;
        "#; // r#"..."# is a raw string: quotes inside need no escaping
        let c = parse(src).unwrap();
        assert_eq!(c.num_qubits, 2);
        assert_eq!(c.num_clbits, 2);
        assert_eq!(c.instructions.len(), 4);
        assert_eq!(
            c.instructions[1],
            Instruction::CX {
                control: 0,
                target: 1
            }
        );
    }

    #[test]
    fn expressions() {
        let c = parse("qreg q[1]; rz(-pi/4) q[0]; u(pi/2, 0.5*pi, (1+1)*pi) q[0]; rx(1e-3) q[0];")
            .unwrap();
        assert_eq!(
            c.instructions[0],
            Instruction::Single {
                gate: Gate::Rz(-PI_CONST / 4.0),
                qubit: 0
            }
        );
        assert_eq!(
            c.instructions[1],
            Instruction::Single {
                gate: Gate::U(PI_CONST / 2.0, PI_CONST / 2.0, 2.0 * PI_CONST),
                qubit: 0
            }
        );
        assert_eq!(
            c.instructions[2],
            Instruction::Single {
                gate: Gate::Rx(1e-3),
                qubit: 0
            }
        );
    }

    #[test]
    fn multiple_registers_and_broadcast() {
        let c = parse("qreg a[2]; qreg b[2]; h b; cx a, b;").unwrap();
        assert_eq!(c.num_qubits, 4);
        assert_eq!(
            c.instructions[0],
            Instruction::Single {
                gate: Gate::H,
                qubit: 2
            }
        );
        assert_eq!(
            c.instructions[3],
            Instruction::CX {
                control: 1,
                target: 3
            }
        );
    }

    #[test]
    fn errors_have_line_numbers() {
        let err = parse("qreg q[2];\nh q[5];").unwrap_err();
        assert_eq!(err.line, 2);
        assert!(err.message.contains("out of range"));
        assert!(parse("qreg q[1];\ngate foo a { h a; }").is_err());
        assert!(parse("qreg q[2]; cx q[0], q[0];").is_err());
    }
}
