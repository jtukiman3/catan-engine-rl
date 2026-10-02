use serde::{Deserialize, Serialize};

/// CPython's MT19937 and getrandbits-based _randbelow, imported after Python
/// initialization so board generation/shuffles and existing seeds stay exact.
#[derive(Clone, Serialize, Deserialize)]
pub struct PythonRandom {
    pub words: Vec<u32>,
    pub index: usize,
}

impl PythonRandom {
    pub fn validate(&self) -> Result<(), String> {
        if self.words.len() != 624 || self.index > 624 {
            return Err("invalid CPython random state".into());
        }
        Ok(())
    }

    fn next(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.words[i] & 0x80000000) | (self.words[(i + 1) % 624] & 0x7fffffff);
                self.words[i] = self.words[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.words[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0 && n <= u32::MAX as usize);
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let result = (self.next() >> (32 - bits)) as usize;
            if result < n {
                return result;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_malformed_state() {
        assert!(
            PythonRandom {
                words: vec![0; 623],
                index: 0
            }
            .validate()
            .is_err()
        );
        assert!(
            PythonRandom {
                words: vec![0; 624],
                index: 625
            }
            .validate()
            .is_err()
        );
    }
}
