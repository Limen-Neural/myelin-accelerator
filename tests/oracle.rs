// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU oracle suite: goldens, seeded cases, and mismatch reporting.
//!
//! Runs in CPU-only CI (`cargo test --locked`). GPU comparison lives in
//! `tests/oracle_gpu.rs` and is capability-gated.

#![allow(clippy::needless_range_loop, clippy::manual_clamp)]

use myelin_accelerator::bitpacking::{
    pack_ternary_matrix, ternary_gemm_ref, ternary_gemv_ref, uniform_group_scales,
};
use myelin_accelerator::oracle::{
    BOUNDARY_LENS, CASE_SEEDS, COSINE_ABS_TOL, COSINE_REL_TOL, CaseRng, LIF_DECAY,
    LIF_REFRACT_TICKS, LIF_RESET, LIF_THRESHOLD, SHIP_EPS, TERNARY_ABS_TOL, TERNARY_REL_TOL,
    assert_exact, assert_f32, check_exact, check_f32, cosine_similarity_batched_oracle, f32_close,
    fill_sat_scores, lcg_next, lcg_unit, lif_step_oracle, lif_step_weighted_oracle,
    pin_poisson_boundary_stimuli, poisson_encode_oracle, satsolver_aux_reduce_best_oracle,
    satsolver_extract_oracle, ternary_gemm_oracle, ternary_gemv_oracle,
};

/// Independent Poisson reference: same NR LCG constants, written in the test.
fn poisson_from_lcg(stimuli: &[f32], seed: u32) -> Vec<u32> {
    stimuli
        .iter()
        .enumerate()
        .map(|(i, &stim)| {
            let mut state = seed ^ (i as u32);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let threshold = stim.min(1.0).max(0.0);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (state >> 8) as f32 * (1.0 / 16_777_216.0);
            u32::from(r < threshold)
        })
        .collect()
}

/// Independent cosine: scalar dots, `eps` written here (not imported).
fn cosine_from_dots(
    queries: &[f32],
    keys: &[f32],
    n_queries: usize,
    n_keys: usize,
    dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_queries * n_keys];
    for q in 0..n_queries {
        for k in 0..n_keys {
            let mut dot = 0.0f32;
            let mut nq = 0.0f32;
            let mut nk = 0.0f32;
            for d in 0..dim {
                let qi = queries[q * dim + d];
                let ki = keys[k * dim + d];
                dot += qi * ki;
                nq += qi * qi;
                nk += ki * ki;
            }
            out[q * n_keys + k] = dot / (nq.sqrt() * nk.sqrt() + 1.0e-8);
        }
    }
    out
}

/// Independent SAT reduce from the CNF layout (does not call the oracle).
fn sat_reduce_from_formula(
    assignment: &[u8],
    scores: &[i32],
    clauses: &[i32],
    n_walkers: usize,
    n_vars: usize,
    n_clauses: usize,
    clause_len: usize,
) -> (Vec<u8>, i32, i32) {
    let mut flags = vec![0u8; n_walkers * n_clauses];
    for w in 0..n_walkers {
        let asgn = &assignment[w * n_vars..w * n_vars + n_vars];
        for c in 0..n_clauses {
            let mut sat = 0u8;
            for l in 0..clause_len {
                let lit = clauses[c * clause_len + l] as u32;
                let var = (lit >> 1) as usize;
                if var >= asgn.len() {
                    continue;
                }
                if (u32::from(asgn[var]) ^ (lit & 1)) != 0 {
                    sat = 1;
                    break;
                }
            }
            flags[w * n_clauses + c] = sat;
        }
    }
    let mut best_score = scores[0];
    let mut best_walker = 0i32;
    for (w, &s) in scores.iter().enumerate().skip(1) {
        if s < best_score || (s == best_score && (w as i32) < best_walker) {
            best_score = s;
            best_walker = w as i32;
        }
    }
    (flags, best_score, best_walker)
}

/// GEMV from unpacked trits (bypasses packed-word decode).
fn gemv_from_trits(
    weights: &[i8],
    scales: &[f32],
    x: &[f32],
    m: usize,
    k: usize,
    group: usize,
) -> Vec<f32> {
    let gpr = k.div_ceil(group);
    let mut y = vec![0.0f32; m];
    for row in 0..m {
        let mut acc = 0.0f32;
        for kk in 0..k {
            let w = weights[row * k + kk] as f32;
            let s = scales[row * gpr + kk / group];
            acc += w * s * x[kk];
        }
        y[row] = acc;
    }
    y
}

// ── LCG / encoding goldens ──────────────────────────────────────────────────

#[test]
fn lcg_golden_seed_zero() {
    // Hand-traced Numerical Recipes step from state 0.
    assert_eq!(lcg_next(0), 1_013_904_223);
    assert_eq!(lcg_next(1_013_904_223), 1_196_435_762);
    let r = lcg_unit(1_196_435_762);
    assert!((r - (4_673_577.0 / 16_777_216.0)).abs() < 1e-12);
    assert!((0.0..1.0).contains(&r));
}

#[test]
fn poisson_encode_golden_single_channel() {
    // seed=0, n=1: r ≈ 0.2786 after two LCG steps.
    let r = {
        let s1 = lcg_next(0);
        lcg_unit(lcg_next(s1))
    };
    assert_exact(
        &poisson_encode_oracle(&[1.0], 0),
        &[1],
        0,
        "n=1 stim=1 seed=0",
    );
    assert_exact(
        &poisson_encode_oracle(&[0.0], 0),
        &[0],
        0,
        "n=1 stim=0 seed=0",
    );
    assert_exact(
        &poisson_encode_oracle(&[0.2], 0),
        &[u32::from(r < 0.2)],
        0,
        "n=1 stim=0.2 seed=0",
    );
    assert_exact(
        &poisson_encode_oracle(&[0.3], 0),
        &[u32::from(r < 0.3)],
        0,
        "n=1 stim=0.3 seed=0",
    );
}

#[test]
fn poisson_encode_empty_and_clamp_and_signed_zero() {
    assert_exact(&poisson_encode_oracle(&[], 7), &[], 7, "n=0");
    // Rates outside [0,1] clamp; -0.0 is a zero threshold → never fires.
    let spikes = poisson_encode_oracle(&[-1.0, -0.0, 2.0, 1.0], 0);
    assert_eq!(spikes[0], 0, "negative rate clamps to 0");
    assert_eq!(spikes[1], 0, "signed zero does not fire");
    assert_eq!(spikes[2], poisson_from_lcg(&[1.0], 2)[0]);
    assert_eq!(spikes[3], poisson_from_lcg(&[1.0], 3)[0]);
}

#[test]
fn poisson_encode_nan_rate_matches_cuda_minmax() {
    // CUDA fminf/fmaxf ignore NaN, so the clamped threshold is 1.0 and r < 1 always fires.
    let spikes = poisson_encode_oracle(&[f32::NAN], 0);
    assert_exact(&spikes, &[1], 0, "n=1 stim=NaN");
    assert_exact(
        &spikes,
        &poisson_from_lcg(&[f32::NAN], 0),
        0,
        "n=1 stim=NaN lcg",
    );
}

#[test]
fn case_rng_same_seed_same_sequence() {
    let mut a = CaseRng::new(42);
    let mut b = CaseRng::new(42);
    let seq_a: Vec<u32> = (0..8).map(|_| a.next_u32()).collect();
    let seq_b: Vec<u32> = (0..8).map(|_| b.next_u32()).collect();
    assert_exact(&seq_a, &seq_b, 42, "same seed");
    assert_exact(
        &seq_a,
        &[
            803_958_421,
            2_993_090_819,
            319_790_930,
            239_788_948,
            608_707_570,
            1_015_077_638,
            1_161_260_381,
            2_661_167_012,
        ],
        42,
        "golden sequence",
    );
}

#[test]
fn poisson_encode_boundary_lengths_and_seeds() {
    for &seed in CASE_SEEDS {
        for &n in BOUNDARY_LENS {
            let mut rng = CaseRng::new(seed.wrapping_mul(0x1000_0001) ^ n as u64);
            let mut stim = vec![0.0f32; n];
            for rate in &mut stim {
                *rate = rng.next_rate_f32();
            }
            pin_poisson_boundary_stimuli(&mut stim);
            let spikes = poisson_encode_oracle(&stim, seed as u32);
            assert_eq!(spikes.len(), n, "seed={seed} n={n} truncated spikes");
            for &s in &spikes {
                assert!(s == 0 || s == 1, "seed={seed} n={n} non-binary spike");
            }
            let shape = format!("n={n}");
            assert_exact(&spikes, &poisson_from_lcg(&stim, seed as u32), seed, &shape);
        }
    }
}

// ── Cosine routing goldens ──────────────────────────────────────────────────

#[test]
fn cosine_similarity_golden_orthogonal_and_identical() {
    let queries = vec![1.0f32, 0.0, 0.0, 1.0];
    let keys = vec![1.0f32, 0.0, 0.0, 1.0];
    let out = cosine_similarity_batched_oracle(&queries, &keys, 2, 2, 2);
    assert_eq!(out.len(), 4);
    let denom_same = 1.0f32 + SHIP_EPS;
    assert_f32(
        &[out[0], out[3]],
        &[1.0 / denom_same, 1.0 / denom_same],
        COSINE_ABS_TOL,
        COSINE_REL_TOL,
        0,
        "q=2 k=2 dim=2 identical",
    );
    assert_f32(
        &[out[1], out[2]],
        &[0.0 / denom_same, 0.0 / denom_same],
        COSINE_ABS_TOL,
        COSINE_REL_TOL,
        0,
        "q=2 k=2 dim=2 orthogonal",
    );
}

#[test]
fn cosine_similarity_empty_shapes() {
    let out = cosine_similarity_batched_oracle(&[], &[], 0, 0, 4);
    assert!(out.is_empty());
    let q = vec![1.0f32, 2.0];
    let out = cosine_similarity_batched_oracle(&q, &[], 1, 0, 2);
    assert!(out.is_empty(), "n_keys=0 must not hide a truncated row");
    let out = cosine_similarity_batched_oracle(&[], &[1.0, 2.0], 0, 1, 2);
    assert!(out.is_empty());
    // dim=0: 0 / eps
    let out = cosine_similarity_batched_oracle(&[], &[], 1, 1, 0);
    assert_f32(
        &out,
        &[0.0 / SHIP_EPS],
        COSINE_ABS_TOL,
        COSINE_REL_TOL,
        0,
        "dim=0",
    );
}

#[test]
fn cosine_similarity_seeded_and_non_multiples() {
    for &seed in CASE_SEEDS {
        for &(nq, nk, dim) in &[(1, 1, 1), (1, 3, 17), (3, 1, 31), (2, 5, 33)] {
            let mut rng =
                CaseRng::new(seed ^ ((nq as u64) << 16) ^ ((nk as u64) << 8) ^ dim as u64);
            let mut queries = vec![0.0f32; nq * dim];
            let mut keys = vec![0.0f32; nk * dim];
            for q in &mut queries {
                *q = rng.next_unit_f32();
            }
            for k in &mut keys {
                *k = rng.next_unit_f32();
            }
            if dim > 0 {
                queries[0] = 0.0;
                keys[0] = -0.0;
            }
            let out = cosine_similarity_batched_oracle(&queries, &keys, nq, nk, dim);
            let shape = format!("n_queries={nq} n_keys={nk} dim={dim}");
            assert_eq!(out.len(), nq * nk, "seed={seed} {shape} truncated");
            for &v in &out {
                assert!(v.is_finite(), "seed={seed} {shape} non-finite cosine {v}");
            }
            let expected = cosine_from_dots(&queries, &keys, nq, nk, dim);
            assert_f32(
                &out,
                &expected,
                COSINE_ABS_TOL,
                COSINE_REL_TOL,
                seed,
                &shape,
            );
        }
    }
}

// ── SAT extract / reduce goldens ────────────────────────────────────────────

fn sat_golden_formula() -> (Vec<u8>, Vec<i32>, Vec<i32>) {
    // (x0 ∨ x1) ∧ (¬x0 ∨ x2)
    let clauses = vec![0, 2, 1, 4];
    let assignment = vec![
        1u8, 0, 1, // walker 0: both clauses sat
        0, 0, 0, // walker 1: first clause unsat
    ];
    let scores = vec![0i32, 1];
    (assignment, scores, clauses)
}

#[test]
fn satsolver_extract_golden() {
    let (assignment, _, _) = sat_golden_formula();
    assert_exact(
        &satsolver_extract_oracle(&assignment, 0, 3, 2),
        &[1, 0, 1],
        0,
        "n_vars=3 n_walkers=2 bw=0",
    );
    assert_exact(
        &satsolver_extract_oracle(&assignment, 1, 3, 2),
        &[0, 0, 0],
        0,
        "n_vars=3 n_walkers=2 bw=1",
    );
    assert_exact(
        &satsolver_extract_oracle(&assignment, -1, 3, 2),
        &[1, 0, 1],
        0,
        "n_vars=3 n_walkers=2 bw=-1 fallback",
    );
    assert_exact(
        &satsolver_extract_oracle(&assignment, 99, 3, 2),
        &[1, 0, 1],
        0,
        "n_vars=3 n_walkers=2 bw=99 fallback",
    );
    assert_exact(
        &satsolver_extract_oracle(&assignment, 0, 0, 2),
        &[],
        0,
        "n_vars=0",
    );
}

#[test]
fn satsolver_aux_reduce_best_golden() {
    let (assignment, scores, clauses) = sat_golden_formula();
    let got = satsolver_aux_reduce_best_oracle(&assignment, &scores, &clauses, 2, 3, 2, 2);
    assert_exact(&got.sat_flags, &[1, 1, 0, 1], 0, "n_walkers=2 n_clauses=2");
    assert_eq!(got.best_score, 0);
    assert_eq!(got.best_walker, 0);

    // Scores are the reduction input, not recomputed from assignments.
    let scores_tie = vec![7i32, 7];
    let tied = satsolver_aux_reduce_best_oracle(&assignment, &scores_tie, &clauses, 2, 3, 2, 2);
    assert_eq!(tied.best_score, 7);
    assert_eq!(tied.best_walker, 0, "equal scores: lower walker index wins");

    let scores_flip = vec![4i32, 1];
    let flipped = satsolver_aux_reduce_best_oracle(&assignment, &scores_flip, &clauses, 2, 3, 2, 2);
    assert_eq!(flipped.best_score, 1);
    assert_eq!(flipped.best_walker, 1);
}

#[test]
fn satsolver_aux_empty_clauses_and_zero_len() {
    let assignment = vec![1u8, 0, 1, 0];
    let scores = vec![3i32, 1];
    let got = satsolver_aux_reduce_best_oracle(&assignment, &scores, &[], 2, 2, 0, 0);
    assert!(got.sat_flags.is_empty());
    assert_eq!(got.best_score, 1);
    assert_eq!(got.best_walker, 1);

    // clause_len=0 → every clause unsatisfied
    let dummy_clauses = vec![];
    let got = satsolver_aux_reduce_best_oracle(&assignment, &scores, &dummy_clauses, 1, 2, 3, 0);
    assert_exact(
        &got.sat_flags,
        &[0, 0, 0],
        0,
        "n_walkers=1 n_clauses=3 clause_len=0",
    );
}

#[test]
fn satsolver_seeded_walkers_not_block_multiples() {
    for &seed in CASE_SEEDS {
        for &(n_walkers, n_vars, n_clauses, clause_len) in
            &[(1, 1, 1, 1), (3, 7, 5, 2), (33, 4, 8, 3), (257, 2, 1, 1)]
        {
            let mut rng = CaseRng::new(seed ^ n_walkers as u64);
            let mut assignment = vec![0u8; n_walkers * n_vars];
            for slot in &mut assignment {
                *slot = rng.next_bit();
            }
            let scores = fill_sat_scores(&mut rng, n_walkers);
            let mut clauses = vec![0i32; n_clauses * clause_len];
            for c in 0..n_clauses {
                for l in 0..clause_len {
                    let var = (rng.next_u32() as usize) % n_vars.max(1);
                    let neg = rng.next_bit() as i32;
                    clauses[c * clause_len + l] = ((var as i32) << 1) | neg;
                }
            }
            let got = satsolver_aux_reduce_best_oracle(
                &assignment,
                &scores,
                &clauses,
                n_walkers,
                n_vars,
                n_clauses,
                clause_len,
            );
            let shape = format!(
                "n_walkers={n_walkers} n_vars={n_vars} n_clauses={n_clauses} clause_len={clause_len}"
            );
            assert_eq!(
                got.sat_flags.len(),
                n_walkers * n_clauses,
                "seed={seed} {shape}"
            );
            let extracted =
                satsolver_extract_oracle(&assignment, got.best_walker, n_vars, n_walkers);
            assert_eq!(
                extracted.len(),
                n_vars,
                "seed={seed} {shape} extract truncated"
            );
            let (exp_flags, exp_score, exp_walker) = sat_reduce_from_formula(
                &assignment,
                &scores,
                &clauses,
                n_walkers,
                n_vars,
                n_clauses,
                clause_len,
            );
            assert_exact(&got.sat_flags, &exp_flags, seed, &shape);
            assert_eq!(got.best_score, exp_score, "seed={seed} {shape}");
            assert_eq!(got.best_walker, exp_walker, "seed={seed} {shape}");
        }
    }
}

// ── Packed ternary goldens ──────────────────────────────────────────────────

#[test]
fn ternary_gemv_oracle_golden_2x4() {
    let w: Vec<i8> = vec![1, 0, -1, 1, 0, 1, 0, -1];
    let packed = pack_ternary_matrix(&w, 2, 4);
    let scales = uniform_group_scales(2, 4, 4, 2.0);
    let x = vec![1.0f32, 2.0, 3.0, 4.0];
    for skip in [false, true] {
        let y = ternary_gemv_oracle(&packed, &scales, &x, 2, 4, 4, skip);
        assert_f32(&y, &[4.0, -4.0], 1e-6, 0.0, 0, "m=2 k=4 group=4");
        let host = ternary_gemv_ref(&packed, &scales, &x, 2, 4, 4, skip);
        assert_f32(&y, &host, 0.0, 0.0, 0, "oracle vs bitpacking ref");
    }
}

#[test]
fn ternary_gemm_oracle_golden_matches_gemv_columns() {
    let w: Vec<i8> = vec![1, 0, -1, 1, 0, 1, 0, -1];
    let packed = pack_ternary_matrix(&w, 2, 4);
    let scales = uniform_group_scales(2, 4, 2, 1.5);
    let n = 3usize;
    let b: Vec<f32> = vec![1.0, 0.0, 2.0, 2.0, 1.0, 0.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0];
    let c = ternary_gemm_oracle(&packed, &scales, &b, 2, 4, n, 2, true);
    for col in 0..n {
        let x: Vec<f32> = (0..4).map(|kk| b[kk * n + col]).collect();
        let y = ternary_gemv_oracle(&packed, &scales, &x, 2, 4, 2, false);
        assert_f32(
            &[c[col]],
            &[y[0]],
            1e-6,
            0.0,
            0,
            &format!("col={col} row=0"),
        );
        assert_f32(
            &[c[n + col]],
            &[y[1]],
            1e-6,
            0.0,
            0,
            &format!("col={col} row=1"),
        );
    }
    let host = ternary_gemm_ref(&packed, &scales, &b, 2, 4, n, 2, true);
    assert_f32(&c, &host, 0.0, 0.0, 0, "oracle vs bitpacking gemm ref");
}

#[test]
fn ternary_gemv_oracle_packed_word_specified() {
    // One row, four trits in a single word, LSB-first:
    // +1, 0, -1, +1 → codes 01 00 10 01 → bits 7..0 = 0b0110_0001 = 0x61.
    let packed = [0x61u32];
    let scales = [2.0f32];
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let y = ternary_gemv_oracle(&packed, &scales, &x, 1, 4, 4, false);
    // 2*(1*1 + 0*2 + (-1)*3 + 1*4) = 4
    assert_f32(&y, &[4.0], 1e-6, 0.0, 0, "packed-word m=1 k=4");
}

#[test]
fn satsolver_aux_oob_literal_does_not_panic() {
    let assignment = vec![1u8, 0];
    let scores = vec![1i32];
    // var = 99 (literal 198) is out of range; remaining literal x0 is sat.
    let clauses = vec![198, 0];
    let got = satsolver_aux_reduce_best_oracle(&assignment, &scores, &clauses, 1, 2, 1, 2);
    assert_exact(&got.sat_flags, &[1], 0, "oob literal skipped");
    let all_oob = vec![-1i32];
    let got = satsolver_aux_reduce_best_oracle(&assignment, &scores, &all_oob, 1, 2, 1, 1);
    assert_exact(&got.sat_flags, &[0], 0, "all-oob clause unsat");
}

#[test]
fn ternary_oracles_empty_k_zero_output() {
    let y = ternary_gemv_oracle(&[], &[], &[], 4, 0, 1, false);
    assert_f32(&y, &[0.0; 4], 0.0, 0.0, 0, "m=4 k=0");
    let c = ternary_gemm_oracle(&[], &[], &[], 3, 0, 2, 1, false);
    assert_f32(&c, &[0.0; 6], 0.0, 0.0, 0, "m=3 k=0 n=2");
    let y0 = ternary_gemv_oracle(&[], &[], &[1.0], 0, 1, 1, false);
    assert!(y0.is_empty());
}

#[test]
fn ternary_oracles_k_not_multiple_of_16_and_extreme_values() {
    for &seed in CASE_SEEDS {
        for &(m, k, n, group) in &[(1, 1, 1, 1), (8, 20, 3, 8), (3, 17, 1, 16), (5, 33, 4, 7)] {
            let mut rng = CaseRng::new(seed ^ ((m as u64) << 24) ^ (k as u64));
            let mut weights = vec![0i8; m * k];
            for w in &mut weights {
                *w = rng.next_trit();
            }
            let packed = pack_ternary_matrix(&weights, m, k);
            let gpr = k.div_ceil(group);
            let mut scales = vec![0.0f32; m * gpr];
            for s in &mut scales {
                *s = rng.next_unit_f32() * 0.5 + 0.75;
            }
            let mut x = vec![0.0f32; k];
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = rng.next_unit_f32();
                if i == 0 {
                    *slot = 0.0;
                }
                if i == 1 && k > 1 {
                    *slot = -0.0;
                }
            }
            if k > 2 {
                x[2] = f32::MIN_POSITIVE;
            }
            let y = ternary_gemv_oracle(&packed, &scales, &x, m, k, group, false);
            let y_skip = ternary_gemv_oracle(&packed, &scales, &x, m, k, group, true);
            let shape = format!("m={m} k={k} group={group}");
            assert_eq!(y.len(), m, "seed={seed} {shape}");
            assert_f32(&y, &y_skip, TERNARY_ABS_TOL, TERNARY_REL_TOL, seed, &shape);
            let from_trits = gemv_from_trits(&weights, &scales, &x, m, k, group);
            assert_f32(&y, &from_trits, 0.0, 0.0, seed, &shape);
            let host = ternary_gemv_ref(&packed, &scales, &x, m, k, group, false);
            assert_f32(&y, &host, 0.0, 0.0, seed, &shape);

            let mut b = vec![0.0f32; k * n];
            for slot in &mut b {
                *slot = rng.next_unit_f32();
            }
            let c = ternary_gemm_oracle(&packed, &scales, &b, m, k, n, group, false);
            assert_eq!(c.len(), m * n, "seed={seed} m={m} k={k} n={n} truncated");
            let host_c = ternary_gemm_ref(&packed, &scales, &b, m, k, n, group, true);
            assert_f32(
                &c,
                &host_c,
                TERNARY_ABS_TOL,
                TERNARY_REL_TOL,
                seed,
                &format!("m={m} k={k} n={n} group={group}"),
            );
        }
    }
}

// ── Mismatch reporting ──────────────────────────────────────────────────────

#[test]
fn mismatch_reports_first_index_seed_and_shape() {
    let err = check_exact(&[1u32, 2, 9], &[1u32, 2, 3], 42, "n=3").unwrap_err();
    assert!(err.contains("index 2"), "{err}");
    assert!(err.contains("seed=42"), "{err}");
    assert!(err.contains("n=3"), "{err}");
    assert!(err.contains("expected 3"), "{err}");
    assert!(err.contains("got 9"), "{err}");
}

#[test]
fn length_mismatch_is_not_hidden_by_zip() {
    let err = check_exact(&[1u8, 2], &[1u8, 2, 3], 7, "n_vars=3").unwrap_err();
    assert!(err.contains("length mismatch"), "{err}");
    assert!(err.contains("truncated"), "{err}");
    assert!(err.contains("seed=7"), "{err}");
    assert!(err.contains("n_vars=3"), "{err}");
}

#[test]
fn nan_never_compares_equal() {
    assert!(!f32_close(f32::NAN, f32::NAN, 1.0, 1.0));
    assert!(!f32_close(f32::NAN, 0.0, 1.0, 1.0));
    let err = check_f32(&[f32::NAN], &[f32::NAN], 1.0, 1.0, 99, "m=1").unwrap_err();
    assert!(err.contains("index 0"), "{err}");
    assert!(err.contains("seed=99"), "{err}");
    assert!(f32_close(0.0, -0.0, 0.0, 0.0));
    assert!(f32_close(f32::INFINITY, f32::INFINITY, 0.0, 0.0));
    assert!(!f32_close(f32::INFINITY, f32::NEG_INFINITY, 1e9, 1.0));
}

// ── Fixed v0.2.0 LIF oracles: hand-computed traces ───────────────────────────
//
// Expected membrane values below are worked by hand in decimal
// (e.g. 0.85·0.5 + 0.5 = 0.925) and compared with a 1e-6 absolute tolerance,
// so they pin the documented dynamics rather than re-deriving them with the
// oracle's own f32 arithmetic. Spike and refractory state are exact.

const HAND_TOL: f32 = 1e-6;

/// State after one tick: spikes, refract, membrane.
#[derive(Debug)]
struct Tick<'a> {
    s: &'a [u32],
    r: &'a [u32],
    v: &'a [f32],
}

impl Tick<'_> {
    /// Exact spikes / refract; membrane within [`HAND_TOL`] of the hand value.
    #[track_caller]
    fn assert_matches(&self, t: usize, expected: &Tick<'_>) {
        let v_ok = self.v.len() == expected.v.len()
            && self
                .v
                .iter()
                .zip(expected.v)
                .all(|(&a, &b)| f32_close(a, b, HAND_TOL, 0.0));
        assert!(
            self.s == expected.s && self.r == expected.r && v_ok,
            "t={t}: got {self:?}, expected {expected:?}"
        );
    }
}

#[test]
fn lif_contract_constants_are_v0_2_0() {
    assert_eq!(
        (LIF_DECAY, LIF_THRESHOLD, LIF_RESET, LIF_REFRACT_TICKS),
        (0.85, 1.0, 0.0, 2)
    );
}

/// Constant 0.5 input: crosses threshold on the third tick, is held at reset
/// for two refractory ticks, then integrates again from reset.
#[test]
fn lif_step_oracle_constant_input_trace() {
    let mut v = [0.0f32];
    let mut r = [0u32];
    // (membrane after tick, refract after tick, spike)
    let expected: [(f32, u32, u32); 8] = [
        (0.5, 0, 0),   // 0.85·0 + 0.5
        (0.925, 0, 0), // 0.85·0.5 + 0.5
        (0.0, 2, 1),   // 0.85·0.925 + 0.5 = 1.28625 ≥ 1 → spike, reset
        (0.0, 1, 0),   // refractory
        (0.0, 0, 0),   // refractory
        (0.5, 0, 0),   // integration resumes from reset
        (0.925, 0, 0),
        (0.0, 2, 1),
    ];
    for (t, &(ev, er, es)) in expected.iter().enumerate() {
        let s = lif_step_oracle(&mut v, &[0.5], &mut r);
        let exp = Tick {
            s: &[es],
            r: &[er],
            v: &[ev],
        };
        Tick {
            s: &s,
            r: &r,
            v: &v,
        }
        .assert_matches(t, &exp);
    }
}

#[test]
fn lif_step_oracle_exact_threshold_spikes_and_just_below_does_not() {
    let mut v = [0.0f32, 0.0];
    let mut r = [0u32, 0];
    let below = f32::from_bits(1.0f32.to_bits() - 1); // 0.99999994
    let s = lif_step_oracle(&mut v, &[1.0, below], &mut r);
    // v == threshold must spike; one ulp below must not (and is kept exactly).
    assert_eq!((s, r, v), (vec![1, 0], [2, 0], [0.0, below]));
}

#[test]
fn lif_step_flushes_operands_and_results_to_signed_zero() {
    let tiny = f32::from_bits(1);
    let min = f32::MIN_POSITIVE;
    let largest = min.next_down();
    for (initial, current, expected) in [
        (tiny, 0.0, 0.0),
        (-tiny, -0.0, -0.0),
        (0.0, tiny, 0.0),
        (-0.0, -tiny, -0.0),
        (-0.0, -0.0, -0.0),
        (-0.0, 0.0, 0.0),
        (min, 0.0, 0.0),
        (-min, 0.0, -0.0),
        // Decay rounds up to MIN_POSITIVE with gradual underflow, but
        // stays below the normal range at full significand precision.
        (f32::from_bits(0x0096_9696), 0.0, 0.0),
        (-f32::from_bits(0x0096_9696), 0.0, -0.0),
        // An unflushed operand would contribute to a normal sum.
        (largest, min, min),
        (min, largest, 0.0),
        // The product alone is subnormal, but the fused result is normal.
        (min, min, 1.85 * min),
    ] {
        let mut v = [initial];
        let mut r = [0];
        let spikes = lif_step_oracle(&mut v, &[current], &mut r);
        assert_eq!((spikes, r), (vec![0], [0]));
        assert_eq!(
            v[0].to_bits(),
            expected.to_bits(),
            "membrane={initial:e}, current={current:e}"
        );
    }
}

#[track_caller]
fn assert_quiet_tick<const N: usize>(
    spikes: Vec<u32>,
    r: [u32; N],
    v: [f32; N],
    expected: [f32; N],
) {
    let actual = (spikes, r, v.map(f32::to_bits));
    let expected = (vec![0; N], [0; N], expected.map(f32::to_bits));
    assert_eq!(actual, expected);
}

#[test]
fn lif_step_weighted_flushes_each_fma_in_input_order() {
    let tiny = f32::from_bits(1);
    let min = f32::MIN_POSITIVE;
    let inputs = [f32::MAX, -tiny, 0.5, 1.0, 0.5];
    let weights = [
        [tiny, 0.0, 0.0, 0.0, 0.0],     // subnormal weight
        [0.0, f32::MAX, 0.0, 0.0, 0.0], // subnormal input
        [0.0, 0.0, min, min, 0.0],      // first half-min flushes before adding min
        [0.0, 0.0, 0.0, min, min],      // last half-min contributes to a normal sum
        [0.0, 0.0, 0.0, 0.0, -min],     // negative underflow in the last FMA
    ];
    let mut v = [0.0, 0.0, 0.0, 0.0, -tiny];
    let mut r = [0; 5];
    let spikes = lif_step_weighted_oracle(
        &mut v,
        weights.as_flattened(),
        &inputs,
        &mut r,
        inputs.len(),
    );
    assert_quiet_tick(spikes, r, v, [0.0, 0.0, min, 1.5 * min, -0.0]);
}

#[test]
fn lif_step_weighted_rounds_at_full_precision_before_flushing() {
    let min = f32::MIN_POSITIVE;
    // min - min * 2^-25 is exactly halfway between min and its predecessor
    // with a 24-bit significand. The tie rounds to min. Subtracting even
    // slightly more produces a result that the device flushes.
    let input = [1.0, 2.0_f32.powi(-25)];
    let weights = [
        [min, -min],
        [min, -min.next_up()],
        [-min, min],
        [-min, min.next_up()],
    ];
    let mut v = [0.0, 0.0, -0.0, -0.0];
    let mut r = [0; 4];
    let spikes =
        lif_step_weighted_oracle(&mut v, weights.as_flattened(), &input, &mut r, input.len());
    assert_quiet_tick(spikes, r, v, [min, 0.0, -min, -0.0]);
}

#[test]
fn lif_step_nonfinite_results_follow_the_threshold_rule() {
    let mut v = [0.0, 0.0, 0.0, f32::NAN];
    let mut r = [0, 0, 0, 1];
    let currents = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let spikes = lif_step_oracle(&mut v, &currents, &mut r);
    assert_eq!((spikes, r), (vec![0, 1, 0, 0], [0, 2, 0, 0]));
    assert!(
        v[0].is_nan() && v[1..] == [0.0, f32::NEG_INFINITY, 0.0],
        "{v:?}"
    );
}

#[test]
fn lif_step_weighted_flushed_weight_times_infinity_is_nan() {
    // Flushing a subnormal weight makes the product zero times infinity.
    let mut v = [0.0];
    let mut r = [0];
    let spikes =
        lif_step_weighted_oracle(&mut v, &[f32::from_bits(1)], &[f32::INFINITY], &mut r, 1);
    assert!(v[0].is_nan());
    assert_eq!((spikes, r), (vec![0], [0]));
}

#[test]
fn lif_step_oracle_ignores_input_while_refractory() {
    let mut v = [0.0f32];
    let mut r = [0u32];
    // Tick 0 spikes. Huge (and negative) inputs during the refractory period
    // must not integrate, spike, or leave residue in the membrane. The first
    // post-refractory tick integrates only the new input from reset.
    let trace: [(f32, Tick<'_>); 4] = [
        (
            1.5,
            Tick {
                s: &[1],
                r: &[2],
                v: &[0.0],
            },
        ),
        (
            100.0,
            Tick {
                s: &[0],
                r: &[1],
                v: &[0.0],
            },
        ),
        (
            -100.0,
            Tick {
                s: &[0],
                r: &[0],
                v: &[0.0],
            },
        ),
        (
            0.25,
            Tick {
                s: &[0],
                r: &[0],
                v: &[0.25],
            },
        ),
    ];
    for (t, (input, exp)) in trace.iter().enumerate() {
        let s = lif_step_oracle(&mut v, &[*input], &mut r);
        Tick {
            s: &s,
            r: &r,
            v: &v,
        }
        .assert_matches(t, exp);
    }
}

#[test]
fn lif_step_oracle_negative_current_decays_below_zero() {
    let mut v = [0.0f32];
    let mut r = [0u32];
    for (t, ev) in [-0.3f32, -0.555, -0.77175].into_iter().enumerate() {
        let s = lif_step_oracle(&mut v, &[-0.3], &mut r);
        let exp = Tick {
            s: &[0],
            r: &[0],
            v: &[ev],
        };
        Tick {
            s: &s,
            r: &r,
            v: &v,
        }
        .assert_matches(t, &exp);
    }
}

/// Four neurons with distinct constant currents over eight ticks.
#[test]
fn lif_step_oracle_multi_neuron_trace() {
    let current = [0.0f32, 0.5, 1.0, -0.3];
    let mut v = [0.0f32; 4];
    let mut r = [0u32; 4];
    let spikes_expected: [[u32; 4]; 8] = [
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
    ];
    let refract_expected: [[u32; 4]; 8] = [
        [0, 0, 2, 0],
        [0, 0, 1, 0],
        [0, 2, 0, 0],
        [0, 1, 2, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 2, 0],
        [0, 2, 1, 0],
    ];
    for t in 0..8 {
        let s = lif_step_oracle(&mut v, &current, &mut r);
        // Silent neuron 0 and saturating neuron 2 always end at reset.
        assert_eq!(
            (s.as_slice(), r, v[0], v[2]),
            (&spikes_expected[t][..], refract_expected[t], 0.0, 0.0),
            "t={t}"
        );
    }
}

#[test]
fn lif_step_weighted_oracle_accumulates_row_major_dot_product() {
    // 2 neurons × 3 inputs, row-major [neuron][input].
    let w = [0.25f32, 0.5, -0.125, 1.0, 0.0, 0.5];
    let mut v = [0.0f32; 2];
    let mut r = [0u32; 2];
    let trace: [([f32; 3], Tick<'_>); 3] = [
        // I0 = 0.25 + 0.5 - 0.125 = 0.625; I1 = 1.0 + 0.5 = 1.5 → spike.
        (
            [1.0, 1.0, 1.0],
            Tick {
                s: &[0, 1],
                r: &[0, 2],
                v: &[0.625, 0.0],
            },
        ),
        // I0 = 0.25 - 0.125 = 0.125; v0 = 0.85·0.625 + 0.125 = 0.65625.
        // Neuron 1 is refractory: input ignored.
        (
            [1.0, 0.0, 1.0],
            Tick {
                s: &[0, 0],
                r: &[0, 1],
                v: &[0.65625, 0.0],
            },
        ),
        // Graded inputs are plain multipliers: I0 = 0.25·2 = 0.5;
        // v0 = 0.85·0.65625 + 0.5 = 1.0578125 → spike.
        (
            [2.0, 0.0, 0.0],
            Tick {
                s: &[1, 0],
                r: &[2, 0],
                v: &[0.0, 0.0],
            },
        ),
    ];
    for (t, (x, exp)) in trace.iter().enumerate() {
        let s = lif_step_weighted_oracle(&mut v, &w, x, &mut r, 3);
        Tick {
            s: &s,
            r: &r,
            v: &v,
        }
        .assert_matches(t, exp);
    }
}

#[test]
fn lif_step_weighted_oracle_accumulates_in_input_index_order() {
    // Sequential f32 accumulation: 1e8 + 1 rounds back to 1e8 (ulp = 8), so
    // the in-order sum is 0. A reordered sum (1e8 - 1e8) + 1 would give 1.0
    // and spike, so this pins the documented index order.
    let w = [1.0e8f32, 1.0, -1.0e8];
    let mut v = [0.0f32];
    let mut r = [0u32];
    let s = lif_step_weighted_oracle(&mut v, &w, &[1.0, 1.0, 1.0], &mut r, 3);
    assert_eq!((s, v), (vec![0], [0.0]));
}

#[test]
#[should_panic(expected = "n_neurons×n_inputs = 2×3 = 6")]
fn lif_step_weighted_oracle_rejects_weight_shape() {
    let mut v = [0.0f32; 2];
    let mut r = [0u32; 2];
    let _ = lif_step_weighted_oracle(&mut v, &[0.0; 5], &[0.0; 3], &mut r, 3);
}

#[test]
#[should_panic(expected = "input_spikes has 2 elements but n_inputs=3")]
fn lif_step_weighted_oracle_rejects_input_len() {
    let mut v = [0.0f32; 2];
    let mut r = [0u32; 2];
    let _ = lif_step_weighted_oracle(&mut v, &[0.0; 6], &[0.0; 2], &mut r, 3);
}

#[test]
#[should_panic(expected = "refract has 1 elements but membrane has n_neurons=2")]
fn lif_step_oracle_rejects_refract_len() {
    let mut v = [0.0f32; 2];
    let mut r = [0u32; 1];
    let _ = lif_step_oracle(&mut v, &[0.0; 2], &mut r);
}

#[test]
#[should_panic(expected = "i_ext has 3 elements but membrane has n_neurons=2")]
fn lif_step_oracle_rejects_current_len() {
    let mut v = [0.0f32; 2];
    let mut r = [0u32; 2];
    let _ = lif_step_oracle(&mut v, &[0.0; 3], &mut r);
}
