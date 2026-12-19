use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
fn pow2_mod_div_kernel(keys: &[u64], n: usize, cap: u64) -> u64 {
    let mut acc: u64 = 0;
    let mut h: u64 = 1469598103934665603;
    for i in 0..n {
        h = h.wrapping_add(keys[i]);
        let slot = h % cap;
        let grp = h / cap;
        h = slot ^ grp;
        acc = acc.wrapping_add(h);
    }
    acc
}

#[inline(never)]
fn mod_add_prime_chain(xs: &[u64], n: usize, p: u64) -> u64 {
    let mut acc: u64 = 0;
    for i in 0..n {
        let x = xs[i] & 65535;
        acc = (acc + x) % p;
    }
    acc
}

#[inline(never)]
fn ring_inc_sum(ring: &[u64], cap: usize, start_idx: usize, steps: usize) -> u64 {
    let mut idx: usize = start_idx;
    let mut acc: u64 = 0;
    for _ in 0..steps {
        acc = acc.wrapping_add(ring[idx]);
        idx = (idx + 1) % cap;
    }
    acc
}

#[inline(never)]
fn lut_gather_u16(lut: &[u64], toks: &[u16], n: usize) -> u64 {
    let mut acc: u64 = 0;
    for i in 0..n {
        let k = toks[i] as usize;
        acc = acc.wrapping_add(lut[k]);
    }
    acc
}

#[inline(never)]
fn dot_u32_exact16(a: &[u32], b: &[u32], n: usize) -> u32 {
    let mut acc: u32 = 0;
    for i in 0..n {
        acc = acc.wrapping_add(a[i].wrapping_mul(b[i]));
    }
    acc
}

fn main() {
    let dyn_z: usize = if std::env::args().len() > 999999 { 1 } else { 0 };
    let n_keys: usize = 65536;
    let keys: Vec<u64> = (0..n_keys)
        .map(|i| (i as u64).wrapping_mul(2654435761).wrapping_add(17))
        .collect();
    let cap_pow2: u64 = black_box(if dyn_z == 0 { 4096 } else { 8192 });
    let p_prime: u64 = black_box(if dyn_z == 0 { 1000000007 } else { 1000000009 });
    let ring_cap: usize = black_box(if dyn_z == 0 { 4093 } else { 4099 });
    let ring_start: usize = black_box(if dyn_z == 0 { 137 } else { 251 });
    let lut: Vec<u64> = (0..65536)
        .map(|i| (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
        .collect();
    let toks: Vec<u16> = (0..n_keys)
        .map(|i| (((i as u64).wrapping_mul(2654435761)) & 65535) as u16)
        .collect();
    let n_vec: usize = black_box(if dyn_z == 0 { 64 } else { 128 });
    let va: Vec<u32> = (0..512).map(|i| (i as u32).wrapping_mul(37).wrapping_add(3)).collect();
    let vb: Vec<u32> = (0..512).map(|i| (i as u32).wrapping_mul(91).wrapping_add(7)).collect();

    let reps1 = 600;
    let t0 = Instant::now();
    let mut s1: u64 = 0;
    for _ in 0..reps1 {
        s1 = s1.wrapping_add(pow2_mod_div_kernel(black_box(&keys), black_box(n_keys), cap_pow2));
    }
    let dt1 = t0.elapsed().as_millis();

    let reps2 = 600;
    let t2 = Instant::now();
    let mut s2: u64 = 0;
    for _ in 0..reps2 {
        s2 = s2.wrapping_add(mod_add_prime_chain(black_box(&keys), black_box(n_keys), p_prime));
    }
    let dt2 = t2.elapsed().as_millis();

    let reps3 = 600;
    let t4 = Instant::now();
    let mut s3: u64 = 0;
    for _ in 0..reps3 {
        s3 = s3.wrapping_add(ring_inc_sum(black_box(&keys), ring_cap, ring_start, black_box(n_keys)));
    }
    let dt3 = t4.elapsed().as_millis();

    let reps4 = 1000;
    let t6 = Instant::now();
    let mut s4: u64 = 0;
    for _ in 0..reps4 {
        s4 = s4.wrapping_add(lut_gather_u16(black_box(&lut), black_box(&toks), black_box(n_keys)));
    }
    let dt4 = t6.elapsed().as_millis();

    let reps5 = 3000000;
    let t8 = Instant::now();
    let mut s5: u32 = 0;
    for _ in 0..reps5 {
        s5 = s5.wrapping_add(dot_u32_exact16(black_box(&va), black_box(&vb), n_vec));
    }
    let dt5 = t8.elapsed().as_millis();

    println!("pow2_mod_div {} {}", s1, dt1);
    println!("mod_add_prime {} {}", s2, dt2);
    println!("ring_inc_sum {} {}", s3, dt3);
    println!("lut_gather_u16 {} {}", s4, dt4);
    println!("dot_u32_exact16 {} {}", s5, dt5);
}
