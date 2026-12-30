//! What a batch is scored with: a machine, and emission tables by class.

use crate::Error;
use tkf_align::{Machine, StateType, EMIT_FLOOR};

/// A pair HMM ready for the shader: transitions, and emission tables that
/// states share by class.
///
/// TKF91, TKF92 and MixFrag have one class. MixDom has one per domain, and
/// MixDom2 one per (domain, fragment) pair, each table already summed over its
/// site classes.
#[derive(Debug, Clone)]
pub struct Model {
    pub(crate) types: Vec<StateType>,
    pub(crate) classes: Vec<usize>,
    pub(crate) symbols: usize,
    /// Mantissas and powers of two: the transitions, then for each class the
    /// match, insert and delete tables.
    pub(crate) weights: Vec<[f32; 2]>,
}

impl Model {
    /// A model whose states all share one substitution matrix `P(t)` (`a` by
    /// `a`, row-major) and equilibrium `pi`, scored as
    /// [`tkf_align::Emissions::build`] scores them.
    ///
    /// # Errors
    ///
    /// As [`Model::with_classes`].
    pub fn new(machine: &Machine, sub_matrix: &[f64], pi: &[f64]) -> Result<Self, Error> {
        Self::with_classes(machine, &vec![0; machine.len()], sub_matrix, pi)
    }

    /// A model whose state `v` emits by class `classes[v]`: `sub_matrices` is
    /// `(c, a, a)` and `pis` is `(c, a)`. The entries for Start and End are
    /// ignored, and a class need not have a state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the lengths disagree, and as
    /// [`Model::with_tables`].
    pub fn with_classes(
        machine: &Machine,
        classes: &[usize],
        sub_matrices: &[f64],
        pis: &[f64],
    ) -> Result<Self, Error> {
        let a = sub_matrices.len().checked_div(pis.len()).unwrap_or(0);
        let c = pis.len().checked_div(a).unwrap_or(0);
        check("pis", c.max(1) * a.max(1), pis.len())?;
        check("sub_matrices", c * a * a, sub_matrices.len())?;
        // A wildcard, index a, is emitted with probability 1.
        let w = a + 1;
        let mut matches = vec![1.0; c * w * w];
        let mut singles = vec![1.0; c * w];
        for k in 0..c {
            for x in 0..a {
                let p = pis[k * a + x] + EMIT_FLOOR;
                singles[k * w + x] = p;
                matches[(k * w + x) * w + a] = p;
                for y in 0..a {
                    matches[(k * w + x) * w + y] =
                        p * (sub_matrices[(k * a + x) * a + y] + EMIT_FLOOR);
                }
            }
        }
        Self::with_tables(machine, classes, w, &matches, &singles, &singles)
    }

    /// A model from its emission probabilities, for a mixture that no single
    /// matrix describes. `symbols` counts the wildcard, which comes last;
    /// `matches` is `(c, symbols, symbols)` by ancestor then descendant, and
    /// `inserts` and `deletes` are `(c, symbols)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if a table is the wrong length, and
    /// [`Error::Range`] if a probability is negative or not finite.
    pub fn with_tables(
        machine: &Machine,
        classes: &[usize],
        symbols: usize,
        matches: &[f64],
        inserts: &[f64],
        deletes: &[f64],
    ) -> Result<Self, Error> {
        let n = machine.len();
        check("classes", n, classes.len())?;
        // Start and End emit nothing, so their entries may say anything.
        let class = |(t, &k): (&StateType, &usize)| if t.emits() { k } else { 0 };
        let classes: Vec<usize> = machine.types().iter().zip(classes).map(class).collect();
        let table = symbols * symbols;
        let c = matches.len().checked_div(table).unwrap_or(0);
        let used = classes.iter().max().map_or(0, |&k| k + 1);
        check("matches", c.max(used) * table, matches.len())?;
        check("inserts", c * symbols, inserts.len())?;
        check("deletes", c * symbols, deletes.len())?;

        let mut weights = Vec::with_capacity(n * n + c * symbols * (symbols + 2));
        for &lt in machine.log_trans_all() {
            weights.push(split("a transition", lt.exp())?);
        }
        for k in 0..c {
            let of = |table: &[f64], len: usize| table[k * len..(k + 1) * len].to_vec();
            for p in of(matches, symbols * symbols)
                .into_iter()
                .chain(of(inserts, symbols))
                .chain(of(deletes, symbols))
            {
                weights.push(split("an emission", p)?);
            }
        }
        Ok(Self {
            types: machine.types().to_vec(),
            classes,
            symbols,
            weights,
        })
    }

    /// The number of states.
    #[must_use]
    pub fn n_states(&self) -> usize {
        self.types.len()
    }

    /// Whether two models can share a batch: they differ only in their numbers.
    pub(crate) fn same_shape(&self, other: &Self) -> bool {
        self.types == other.types
            && self.classes == other.classes
            && self.symbols == other.symbols
            && self.weights.len() == other.weights.len()
    }
}

fn check(what: &'static str, want: usize, got: usize) -> Result<(), Error> {
    if want == got && got > 0 {
        Ok(())
    } else {
        Err(Error::Shape { what, want, got })
    }
}

/// A probability as a mantissa in `[1, 2)` and a power of two. The floored
/// product of two zero probabilities is 1e-60, which no `f32` holds.
fn split(what: &'static str, value: f64) -> Result<[f32; 2], Error> {
    let p = value;
    if !p.is_finite() || p < 0.0 {
        return Err(Error::Range { what, value });
    }
    if p < f64::MIN_POSITIVE {
        return Ok([0.0, 0.0]);
    }
    let e = ((p.to_bits() >> 52) as i32) - 1023;
    let m = (p * 2f64.powi(-e)) as f32;
    // Rounding to f32 can carry the mantissa up to 2, which is still a
    // correct product and well inside the range the shader expects.
    Ok([m, e as f32])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitting_a_probability_keeps_its_value() {
        for p in [1.0, 0.75, 0.05, 1e-30, 1e-60, 3.7e-300] {
            let [m, e] = split("p", p).unwrap();
            assert!((1.0..=2.0).contains(&m), "{p}: mantissa {m}");
            let back = f64::from(m) * 2f64.powi(e as i32);
            assert!((back / p - 1.0).abs() < 1e-7, "{p} came back as {back}");
        }
        assert_eq!(split("p", 0.0).unwrap(), [0.0, 0.0]);
        assert!(split("p", -0.1).is_err() && split("p", f64::NAN).is_err());
    }

    #[test]
    fn shapes_and_ranges_are_checked() {
        let ln = |p: f64| p.ln();
        let mut lt = vec![ln(0.2); 25];
        let machine = Machine::new(lt.clone(), &[0, 1, 2, 3, 4]).unwrap();
        let (sub, pi) = (vec![0.25; 16], vec![0.25; 4]);
        assert_eq!(Model::new(&machine, &sub, &pi).unwrap().symbols, 5);
        assert!(Model::new(&machine, &sub[1..], &pi).is_err());
        assert!(Model::new(&machine, &[], &[]).is_err());
        assert!(Model::with_classes(&machine, &[0, 0, 1, 0, 0], &sub, &pi).is_err());
        // A class that no state uses is no error.
        let (two_subs, two_pis) = (sub.repeat(2), pi.repeat(2));
        assert!(Model::with_classes(&machine, &[0; 5], &two_subs, &two_pis).is_ok());
        // Start and End emit nothing, so any class will do for them.
        let model = Model::with_classes(&machine, &[7, 0, 0, 0, 9], &sub, &pi).unwrap();
        assert!(model.same_shape(&Model::new(&machine, &sub, &pi).unwrap()));
        // Past the range of an f32, and zero.
        for tiny in [-100.0, f64::NEG_INFINITY] {
            lt[7] = tiny;
            let machine = Machine::new(lt.clone(), &[0, 1, 2, 3, 4]).unwrap();
            assert!(Model::new(&machine, &sub, &pi).is_ok());
        }
        lt[7] = 800.0;
        if let Ok(machine) = Machine::new(lt, &[0, 1, 2, 3, 4]) {
            assert!(matches!(
                Model::new(&machine, &sub, &pi),
                Err(Error::Range { .. })
            ));
        }
    }
}
