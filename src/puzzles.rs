//! The 2015 "Bitcoin puzzle transaction": puzzle N's private key lies in [2^(N-1), 2^N).

pub struct Puzzle {
    pub n: u32,
    pub address: &'static str,
    /// Known private key (hex, no 0x) for solved puzzles.
    pub key_hex: Option<&'static str>,
}

impl Puzzle {
    pub fn hash160(&self) -> [u8; 20] {
        address_to_hash160(self.address).expect("embedded address is valid")
    }

    pub fn key(&self) -> Option<u128> {
        self.key_hex.and_then(|h| u128::from_str_radix(h, 16).ok())
    }

    /// Inclusive start / exclusive end of the key range. Only for n <= 127.
    pub fn range(&self) -> (u128, u128) {
        assert!(self.n >= 1 && self.n <= 127, "only puzzles 1..=127 fit the scanner");
        (1u128 << (self.n - 1), 1u128 << self.n)
    }
}

static DATA: &str = include_str!("puzzles.txt");

pub fn all() -> Vec<Puzzle> {
    DATA.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            let n = it.next().unwrap().parse().unwrap();
            let address = it.next().unwrap();
            let key = it.next().unwrap();
            Puzzle { n, address, key_hex: (key != "-").then_some(key) }
        })
        .collect()
}

pub fn get(n: u32) -> Option<Puzzle> {
    all().into_iter().find(|p| p.n == n)
}

/// Decode a P2PKH (version 0x00) Base58Check address to its 20-byte HASH160.
pub fn address_to_hash160(addr: &str) -> Option<[u8; 20]> {
    let raw = bs58::decode(addr).with_check(Some(0x00)).into_vec().ok()?;
    if raw.len() != 21 {
        return None;
    }
    raw[1..].try_into().ok()
}

#[cfg(test)]
pub fn hash160_to_address(h: &[u8; 20]) -> String {
    let mut v = vec![0x00];
    v.extend_from_slice(h);
    bs58::encode(v).with_check().into_string()
}

/// Wallet Import Format for a compressed-pubkey mainnet key.
pub fn key_to_wif(key: u128) -> String {
    let mut v = vec![0x80];
    v.extend_from_slice(&key_to_bytes32(key));
    v.push(0x01);
    bs58::encode(v).with_check().into_string()
}

pub fn key_to_bytes32(key: u128) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[16..].copy_from_slice(&key.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use secp256k1::{PublicKey, Secp256k1, SecretKey};

    #[test]
    fn table_is_complete() {
        let ps = all();
        assert_eq!(ps.len(), 160);
        for (i, p) in ps.iter().enumerate() {
            assert_eq!(p.n as usize, i + 1);
            assert!(address_to_hash160(p.address).is_some(), "bad address for #{}", p.n);
        }
    }

    /// Every solved key in the table must hash to the listed address and sit in its range.
    #[test]
    fn solved_keys_match_addresses() {
        use ripemd::Ripemd160;
        use sha2::{Digest, Sha256};
        let secp = Secp256k1::new();
        let mut checked = 0;
        for p in all() {
            let Some(hex) = p.key_hex else { continue };
            let padded = format!("{hex:0>64}");
            let mut bytes = [0u8; 32];
            for i in 0..32 {
                bytes[i] = u8::from_str_radix(&padded[i * 2..i * 2 + 2], 16).unwrap();
            }
            let sk = SecretKey::from_slice(&bytes).unwrap();
            let pk = PublicKey::from_secret_key(&secp, &sk).serialize();
            let h: [u8; 20] = Ripemd160::digest(Sha256::digest(pk)).into();
            assert_eq!(h, p.hash160(), "puzzle #{} mismatch", p.n);
            // Bit length of the key must equal the puzzle number.
            let trimmed = hex.trim_start_matches('0');
            let first = trimmed.chars().next().unwrap().to_digit(16).unwrap();
            let bits = (trimmed.len() as u32 - 1) * 4 + (32 - first.leading_zeros());
            assert_eq!(bits, p.n, "puzzle #{} key outside its range", p.n);
            checked += 1;
        }
        assert!(checked >= 80);
    }

    #[test]
    fn address_round_trip_and_wif() {
        let p = get(71).unwrap();
        assert_eq!(p.address, "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU");
        assert_eq!(hash160_to_address(&p.hash160()), p.address);
        // Private key 1, compressed.
        assert_eq!(key_to_wif(1), "KwDiBf89QgGbjEhKnhXJuH7LrciVrZi3qYjgd9M7rFU73sVHnoWn");
    }
}
