//! Complex numbers, written from scratch.
//!
//! A quantum state is a list of complex amplitudes, so this is the most basic
//! building block. Real projects would use the `num-complex` crate; writing it
//! here shows three Rust ideas at once:
//!
//! * a `struct` holding plain data,
//! * `#[derive(...)]`, which asks the compiler to write common code for us,
//! * operator overloading through *traits* (`Add`, `Mul`, ...), which is how
//!   `a + b` works for our own type.

use std::fmt;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

/// A complex number `re + i im`.
///
/// `Clone, Copy` make it behave like an `f64`: assigning or passing it copies
/// the 16 bytes instead of *moving* ownership (see the learning guide on
/// ownership). `Debug` lets us print it with `{:?}`, `PartialEq` allows `==`,
/// and `Default` gives `0 + 0i`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    // `const` items are computed at compile time and cost nothing at run time.
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };
    pub const I: Complex = Complex { re: 0.0, im: 1.0 };

    /// `const fn` can also be evaluated at compile time, so it can build constants.
    pub const fn new(re: f64, im: f64) -> Self {
        Complex { re, im } // field init shorthand: `re` means `re: re`
    }

    /// r e^(i theta)
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Complex::new(r * theta.cos(), r * theta.sin())
    }

    /// e^(i theta): a pure phase, used everywhere in quantum gates.
    pub fn phase(theta: f64) -> Self {
        Complex::from_polar(1.0, theta)
    }

    /// Complex conjugate. Takes `self` by value: fine, because `Complex` is `Copy`.
    pub fn conj(self) -> Self {
        Complex::new(self.re, -self.im)
    }

    /// |z|^2. This is the *probability* when z is an amplitude (Born's rule).
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    pub fn scale(self, k: f64) -> Self {
        Complex::new(self.re * k, self.im * k)
    }

    /// True when both parts are within `tol` of `other` (floating point is never exact).
    pub fn approx_eq(self, other: Complex, tol: f64) -> bool {
        (self.re - other.re).abs() <= tol && (self.im - other.im).abs() <= tol
    }
}

// Implementing the `Add` trait is what makes `a + b` compile for `Complex`.
// `type Output` says what type the sum has.
impl Add for Complex {
    type Output = Complex;
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

/// (a + ib)(c + id) = (ac - bd) + i(ad + bc)
impl Mul for Complex {
    type Output = Complex;
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

/// A complex number times a real number: `z * 0.5`.
impl Mul<f64> for Complex {
    type Output = Complex;
    fn mul(self, rhs: f64) -> Complex {
        self.scale(rhs)
    }
}

impl Neg for Complex {
    type Output = Complex;
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

/// `a += b`. Takes `&mut self`: it changes the value in place.
impl AddAssign for Complex {
    fn add_assign(&mut self, rhs: Complex) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

/// `Display` controls how `{}` prints the value, e.g. `0.7071+0.0000i`.
impl fmt::Display for Complex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im >= 0.0 {
            write!(f, "{:.4}+{:.4}i", self.re, self.im)
        } else {
            write!(f, "{:.4}-{:.4}i", self.re, -self.im)
        }
    }
}

// Unit tests live next to the code, inside a module that is only compiled for
// `cargo test`. `use super::*` imports everything from the file above.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i_squared_is_minus_one() {
        assert_eq!(Complex::I * Complex::I, -Complex::ONE);
    }

    #[test]
    fn multiplication_and_conjugate() {
        let z = Complex::new(3.0, 4.0);
        assert_eq!(z.norm_sqr(), 25.0);
        assert_eq!(z * z.conj(), Complex::new(25.0, 0.0));
        assert_eq!(z.abs(), 5.0);
    }

    #[test]
    fn euler() {
        // e^(i pi) = -1
        assert!(Complex::phase(std::f64::consts::PI).approx_eq(-Complex::ONE, 1e-12));
    }

    #[test]
    fn display() {
        assert_eq!(format!("{}", Complex::new(0.5, -0.25)), "0.5000-0.2500i");
    }
}
