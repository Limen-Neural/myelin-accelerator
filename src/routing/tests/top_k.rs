// Copyright 2026 Raul Montoya Cardenas
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::*;

fn repeated_max_top_k(row: &[f32], k: usize, kind: RoutingScoreKind) -> Vec<i32> {
    use RoutingScoreKind::{Logits, Probabilities};

    let mut remaining: Vec<Option<f32>> = row
        .iter()
        .map(|&score| {
            Some(match kind {
                Logits if score.is_nan() => f32::NEG_INFINITY,
                Probabilities if !score.is_finite() || score <= 0.0 => 0.0,
                _ => score,
            })
        })
        .collect();
    let mut indices = vec![-1; k];
    for slot in &mut indices {
        let mut best = None;
        for (index, &candidate) in remaining.iter().enumerate() {
            if let Some(score) = candidate
                && best.is_none_or(|(_, best_score)| score > best_score)
            {
                // A strict comparison keeps the first index on ties.
                best = Some((index, score));
            }
        }
        let Some((index, _)) = best else {
            break;
        };
        *slot = i32::try_from(index).expect("test rows fit in i32");
        remaining[index] = None;
    }
    indices
}

#[test]
fn top_k_matches_repeated_max_on_rank_and_padding_fixture() {
    use RoutingScoreKind::{Logits, Probabilities};

    let row = [0.0, f32::NAN, 0.75_f32.next_down(), 0.75, 0.75, -0.25];
    for (kind, expected) in [
        (Logits, [3, 4, 2, 0, 5, 1, -1, -1]),
        (Probabilities, [3, 4, 2, 0, 1, 5, -1, -1]),
    ] {
        assert_eq!(repeated_max_top_k(&row, expected.len(), kind), expected);
        assert_eq!(top_k_row(&row, expected.len(), kind), expected);
    }
}

#[test]
fn top_k_matches_repeated_max_on_seeded_rows() {
    use RoutingScoreKind::{Logits, Probabilities};

    const SEED: u64 = 0x4d59_5df4_d0f3_3173;
    // Sampling with replacement creates ties in both score modes.
    let scores = [
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        0.25,
        0.5_f32.next_down(),
        0.5,
        0.5_f32.next_up(),
        1.0,
        f32::INFINITY,
        f32::NAN,
    ];
    let mut state = SEED;
    for width in 0..=16 {
        for sample in 0..4 {
            let row: Vec<_> = (0..width)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    scores[(state >> 32) as usize % scores.len()]
                })
                .collect();
            for kind in [Logits, Probabilities] {
                for k in 0..=8 {
                    assert_eq!(
                        top_k_row(&row, k, kind),
                        repeated_max_top_k(&row, k, kind),
                        "seed={SEED:#018x}, width={width}, sample={sample}, {kind:?}, k={k}, row={row:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn top_k_ranks_values_then_lower_index() {
    use RoutingScoreKind::{Logits, Probabilities};
    assert_eq!(top_k_row(&[0.1, f32::NAN, 0.9], 2, Logits), vec![2, 0]);
    assert_eq!(top_k_row(&[f32::NAN, f32::NAN], 2, Logits), vec![0, 1]);
    assert_eq!(top_k_row(&[1.0, 1.0, 1.0], 2, Logits), vec![0, 1]);
    assert_eq!(top_k_row(&[1.0], 3, Logits), vec![0, -1, -1]);
    assert_eq!(top_k_row(&[], 2, Logits), vec![-1, -1]);
    assert_eq!(
        top_k_row(&[f32::INFINITY, 0.25, f32::NAN], 2, Probabilities),
        vec![1, 0]
    );
}

#[test]
fn top_k_treats_signed_zero_as_equal_and_keeps_lower_index() {
    use RoutingScoreKind::{Logits, Probabilities};
    assert_eq!(top_k_row(&[-0.0, 0.0, -1.0], 3, Logits), vec![0, 1, 2]);
    assert_eq!(
        top_k_row(&[0.0, -0.0, -1.0], 3, Probabilities),
        vec![0, 1, 2]
    );
}

#[test]
fn top_k_order_survives_probability_underflow() {
    // Both losing routes round to probability 0; their logits still rank.
    assert_eq!(
        top_k_row(&[0.0, -500.0, -400.0], 3, RoutingScoreKind::Logits),
        vec![0, 2, 1]
    );
}

#[test]
fn adjusted_score_is_single_rounded() {
    let (state, adaptation, scale) = (1.0f32 + f32::EPSILON, 1.0f32 + f32::EPSILON, 1.0f32);
    assert_eq!(adjusted_score(state, adaptation, scale), 0.0);
    let (a, s) = (1.0f32 + f32::EPSILON, 1.0f32 - f32::EPSILON / 2.0);
    let product = a * s;
    assert_eq!(
        adjusted_score(product, a, s),
        (-2.0f32.powi(-24)) + 2.0f32.powi(-47)
    );
    assert_ne!(adjusted_score(product, a, s), 0.0);
}
