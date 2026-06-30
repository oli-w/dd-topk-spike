use std::sync::{Arc, Mutex};

use differential_dataflow::input::Input;
use differential_dataflow::operators::arrange::{Arranged, TraceAgent};
use differential_dataflow::trace::implementations::{ValBuilder, ValSpine};
use timely::order::Product;

fn make_push<K: Copy, V, T>() -> impl FnMut(&mut Vec<((K, V), T, i32)>, &K, &mut Vec<(V, T, i32)>) {
    |container, key, updates| {
        for (val, time, diff) in updates.drain(..) {
            container.push(((*key, val), time, diff));
        }
    }
}

/// Run a top_k dataflow with total-order timestamps (u32).
fn run_topk(
    k: usize,
    rounds: Vec<Vec<(u64, u64, i32)>>,
) -> Vec<((u64, u64), u32, i32)> {
    let output = Arc::new(Mutex::new(Vec::new()));
    let output2 = output.clone();

    timely::execute_directly(move |worker| {
        let (mut input, probe) = worker.dataflow::<u32, _, _>(|scope| {
            let (input, edges) = scope.new_collection::<_, i32>();
            let arranged = edges.arrange_by_key();

            let result: Arranged<'_, TraceAgent<ValSpine<u64, u64, u32, i32>>> =
                dd_topk_spike::min_tactic::top_k::<_, ValBuilder<u64, u64, u32, i32>, _, _>(
                    arranged, "TopK", k, make_push(),
                );

            let (probe, _) = result
                .as_collection(|k, v| (*k, *v))
                .inspect(move |x| output2.lock().unwrap().push(x.clone()))
                .probe();
            (input, probe)
        });

        for (round, updates) in rounds.into_iter().enumerate() {
            for (key, val, diff) in updates {
                input.update((key, val), diff);
            }
            input.advance_to((round + 1) as u32);
            input.flush();
            worker.step_while(|| probe.less_than(input.time()));
        }
    });

    let mut result = Arc::try_unwrap(output).unwrap().into_inner().unwrap();
    result.sort();
    result
}

/// Run a reduce_abelian baseline that picks the first k values with positive diff.
fn run_baseline(
    k: usize,
    rounds: Vec<Vec<(u64, u64, i32)>>,
) -> Vec<((u64, u64), u32, i32)> {
    let output = Arc::new(Mutex::new(Vec::new()));
    let output2 = output.clone();

    timely::execute_directly(move |worker| {
        let (mut input, probe) = worker.dataflow::<u32, _, _>(|scope| {
            let (input, edges) = scope.new_collection::<_, i32>();
            let arranged = edges.arrange_by_key();

            let baseline = arranged.reduce_abelian::<_, ValBuilder<_, _, _, _>, ValSpine<_, _, _, _>, _>(
                "Baseline",
                move |_key, input: &[(&u64, i32)], output: &mut Vec<(u64, i32)>| {
                    let mut count = 0;
                    for &(val, diff) in input.iter() {
                        if diff > 0 {
                            output.push((*val, 1));
                            count += 1;
                            if count >= k { return; }
                        }
                    }
                },
                |container, key, updates| {
                    for (val, time, diff) in updates.drain(..) {
                        container.push(((*key, val), time, diff));
                    }
                },
            );

            let (probe, _) = baseline
                .as_collection(|k, v| (*k, *v))
                .inspect(move |x| output2.lock().unwrap().push(x.clone()))
                .probe();
            (input, probe)
        });

        for (round, updates) in rounds.into_iter().enumerate() {
            for (key, val, diff) in updates {
                input.update((key, val), diff);
            }
            input.advance_to((round + 1) as u32);
            input.flush();
            worker.step_while(|| probe.less_than(input.time()));
        }
    });

    let mut result = Arc::try_unwrap(output).unwrap().into_inner().unwrap();
    result.sort();
    result
}

type PT = Product<u32, u32>;

/// Run top_k_partial_order with Product<u32,u32> timestamps.
/// Uses an outer u32 scope with an inner scoped scope for Product timestamps.
/// Each round: (advance_outer_to, [(key, val, Product_time, diff)]).
fn run_topk_partial(
    k: usize,
    rounds: Vec<(u32, Vec<(u64, u64, PT, i32)>)>,
) -> Vec<((u64, u64), PT, i32)> {
    use timely::dataflow::operators::vec::UnorderedInput;
    use timely::order::PartialOrder;

    let output = Arc::new(Mutex::new(Vec::new()));
    let output2 = output.clone();

    timely::execute_directly(move |worker| {
        let (mut handle, mut initial_cap, probe) = worker.dataflow::<u32, _, _>(|outer| {
            outer.scoped::<PT, _, _>("partial", |inner| {
                let ((handle, cap), stream) =
                    inner.new_unordered_input::<((u64, u64), PT, i32)>();

                use differential_dataflow::collection::AsCollection;
                let collection = stream.as_collection();
                let arranged = collection.arrange_by_key();

                let result: Arranged<'_, TraceAgent<ValSpine<u64, u64, PT, i32>>> =
                    dd_topk_spike::min_tactic::top_k_partial_order::<
                        _,
                        ValBuilder<u64, u64, PT, i32>,
                        _,
                        _,
                    >(arranged, "TopKPartial", k, make_push());

                let (probe, _) = result
                    .as_collection(|k, v| (*k, *v))
                    .inspect(move |x| output2.lock().unwrap().push(x.clone()))
                    .leave(outer)
                    .probe();

                (handle, cap, probe)
            })
        });

        // Send all data using delayed capabilities from the initial cap at (0,0),
        // then advance past each round boundary to let the reduce process.
        let mut caps: Vec<timely::dataflow::operators::ActivateCapability<PT>> = Vec::new();

        for (_advance_outer_to, updates) in &rounds {
            for &(key, val, ref time, diff) in updates {
                let time_cap = initial_cap.delayed(time);
                handle.activate().session(&time_cap).give(((key, val), time.clone(), diff));
                caps.push(time_cap);
            }
        }

        // Drop all per-update caps; keep only the initial one for advancement.
        caps.clear();

        for (advance_outer_to, _updates) in &rounds {
            // Advance past all times in this round. advance_outer_to controls
            // the outer coordinate; use a matching inner to dominate joins.
            let next_time = PT::new(*advance_outer_to, *advance_outer_to);
            if initial_cap.time().less_equal(&next_time) {
                initial_cap = initial_cap.delayed(&next_time);
            }
            worker.step_while(|| probe.less_than(advance_outer_to));
        }

        drop(initial_cap);
        worker.step_while(|| !probe.done());
    });

    let mut result = Arc::try_unwrap(output).unwrap().into_inner().unwrap();
    result.sort();
    result
}

// ─── Total-order tests ──────────────────────────────────────────────────────

#[test]
fn top1_single_key_picks_minimum() {
    let out = run_topk(1, vec![
        vec![(1, 30, 1), (1, 10, 1), (1, 20, 1)],
    ]);
    assert_eq!(out, vec![((1, 10), 0, 1)]);
}

#[test]
fn top1_multiple_keys_independent() {
    let out = run_topk(1, vec![
        vec![
            (1, 30, 1), (1, 10, 1), (1, 20, 1),
            (2, 5, 1), (2, 15, 1),
            (3, 100, 1),
        ],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((2, 5), 0, 1),
        ((3, 100), 0, 1),
    ]);
}

#[test]
fn top3_picks_three_smallest() {
    let out = run_topk(3, vec![
        vec![(1, 50, 1), (1, 10, 1), (1, 40, 1), (1, 20, 1), (1, 30, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 20), 0, 1),
        ((1, 30), 0, 1),
    ]);
}

#[test]
fn top3_fewer_than_k_values() {
    let out = run_topk(3, vec![
        vec![(1, 50, 1), (1, 10, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 50), 0, 1),
    ]);
}

#[test]
fn top1_remove_min_promotes_next() {
    let out = run_topk(1, vec![
        vec![(1, 10, 1), (1, 20, 1), (1, 30, 1)],
        vec![(1, 10, -1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 10), 1, -1),
        ((1, 20), 1, 1),
    ]);
}

#[test]
fn top1_insert_new_min_demotes_old() {
    let out = run_topk(1, vec![
        vec![(1, 20, 1), (1, 30, 1)],
        vec![(1, 5, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 5), 1, 1),
        ((1, 20), 0, 1),
        ((1, 20), 1, -1),
    ]);
}

#[test]
fn top3_remove_min_promotes_fourth() {
    let out = run_topk(3, vec![
        vec![(1, 10, 1), (1, 20, 1), (1, 30, 1), (1, 40, 1), (1, 50, 1)],
        vec![(1, 10, -1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 10), 1, -1),
        ((1, 20), 0, 1),
        ((1, 30), 0, 1),
        ((1, 40), 1, 1),
    ]);
}

#[test]
fn top3_insert_below_k_demotes_kth() {
    let out = run_topk(3, vec![
        vec![(1, 20, 1), (1, 30, 1), (1, 40, 1), (1, 50, 1)],
        vec![(1, 5, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 5), 1, 1),
        ((1, 20), 0, 1),
        ((1, 30), 0, 1),
        ((1, 40), 0, 1),
        ((1, 40), 1, -1),
    ]);
}

#[test]
fn top5_multiplicity_consumes_k() {
    // (val=10, diff=3), (val=20, diff=3), (val=30, diff=4).
    // Top-5 by combined multiplicity: 3 copies of 10, 2 copies of 20 = 5 total.
    // Expected output: (10, 3), (20, 2).
    let out = run_topk(5, vec![
        vec![(1, 10, 1), (1, 10, 1), (1, 10, 1), (1, 20, 1), (1, 20, 1), (1, 20, 1), (1, 30, 1), (1, 30, 1), (1, 30, 1), (1, 30, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 3),
        ((1, 20), 0, 2),
    ]);
}

#[test]
fn retract_last_value_clean_removal() {
    let out = run_topk(1, vec![
        vec![(1, 42, 1)],
        vec![(1, 42, -1)],
    ]);
    assert_eq!(out, vec![
        ((1, 42), 0, 1),
        ((1, 42), 1, -1),
    ]);
}

#[test]
fn retract_all_values_multi_key() {
    let out = run_topk(1, vec![
        vec![(1, 10, 1), (1, 20, 1), (2, 5, 1)],
        vec![(1, 10, -1), (1, 20, -1), (2, 5, -1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 10), 1, -1),
        ((2, 5), 0, 1),
        ((2, 5), 1, -1),
    ]);
}

#[test]
fn retract_all_top3_values() {
    let out = run_topk(3, vec![
        vec![(1, 10, 1), (1, 20, 1), (1, 30, 1)],
        vec![(1, 10, -1), (1, 20, -1), (1, 30, -1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 10), 1, -1),
        ((1, 20), 0, 1),
        ((1, 20), 1, -1),
        ((1, 30), 0, 1),
        ((1, 30), 1, -1),
    ]);
}

#[test]
fn top1_matches_baseline_multi_round() {
    let rounds = vec![
        vec![(1, 30, 1), (1, 10, 1), (1, 20, 1), (2, 5, 1), (2, 15, 1)],
        vec![(1, 10, -1)],
        vec![(1, 5, 1)],
        vec![(2, 5, -1), (2, 15, -1)],
        vec![(1, 5, -1), (1, 20, -1), (1, 30, -1)],
    ];
    let topk_out = run_topk(1, rounds.clone());
    let base_out = run_baseline(1, rounds);
    assert_eq!(topk_out, base_out);
}

#[test]
fn top3_matches_baseline_multi_round() {
    let rounds = vec![
        vec![
            (1, 10, 1), (1, 20, 1), (1, 30, 1), (1, 40, 1), (1, 50, 1),
            (2, 5, 1), (2, 15, 1),
        ],
        vec![(1, 10, -1)],
        vec![(1, 5, 1)],
        vec![(1, 5, -1), (1, 20, -1), (1, 30, -1)],
        vec![(2, 1, 1)],
    ];
    let topk_out = run_topk(3, rounds.clone());
    let base_out = run_baseline(3, rounds);
    assert_eq!(topk_out, base_out);
}

#[test]
fn multiple_retractions_and_reinsertions() {
    let rounds = vec![
        vec![(1, 10, 1), (1, 20, 1), (1, 30, 1)],
        vec![(1, 10, -1)],
        vec![(1, 10, 1)],
        vec![(1, 10, -1), (1, 20, -1)],
    ];
    let topk_out = run_topk(1, rounds.clone());
    let base_out = run_baseline(1, rounds);
    assert_eq!(topk_out, base_out);
}

// ─── Multiplicity edge cases ────────────────────────────────────────────────

#[test]
fn single_value_multiplicity_exceeds_k() {
    // One value with diff=10, k=3 → clamp to diff=3.
    let out = run_topk(3, vec![
        vec![(1, 42, 10)],
    ]);
    assert_eq!(out, vec![((1, 42), 0, 3)]);
}

#[test]
fn multiplicity_exactly_k() {
    // Two values: (10, diff=2), (20, diff=1). k=3 → exactly fills.
    let out = run_topk(3, vec![
        vec![(1, 10, 2), (1, 20, 1)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 2),
        ((1, 20), 0, 1),
    ]);
}

#[test]
fn partial_retraction_frees_slots() {
    // Round 0: (10, diff=3). k=3 → output (10, 3).
    // Round 1: retract 2 copies of 10, so (10, diff=1). Now 2 slots free.
    //   Also (20, diff=5) exists → clamped to (20, 2). Output: (10, 1), (20, 2).
    let out = run_topk(3, vec![
        vec![(1, 10, 3)],
        vec![(1, 10, -2), (1, 20, 5)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 3),
        ((1, 10), 1, -2),
        ((1, 20), 1, 2),
    ]);
}

#[test]
fn k_zero_emits_nothing() {
    let out = run_topk(0, vec![
        vec![(1, 10, 1), (1, 20, 1)],
    ]);
    assert_eq!(out, vec![]);
}

#[test]
fn net_zero_diff_not_emitted() {
    // Insert and retract in same round → net zero, nothing emitted.
    let out = run_topk(3, vec![
        vec![(1, 10, 1), (1, 10, -1), (1, 20, 1)],
    ]);
    assert_eq!(out, vec![((1, 20), 0, 1)]);
}

#[test]
fn multiplicity_increase_across_rounds() {
    // Round 0: (10, diff=1). k=3 → output (10, 1).
    // Round 1: add 2 more copies → (10, diff=3). k=3 → output (10, 3). Delta: +2.
    let out = run_topk(3, vec![
        vec![(1, 10, 1)],
        vec![(1, 10, 2)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 10), 1, 2),
    ]);
}

#[test]
fn multiplicity_increase_clamped_by_k() {
    // Round 0: (10, diff=2). k=3 → output (10, 2).
    // Round 1: add 5 more → (10, diff=7). k=3 → still clamped to (10, 3). Delta: +1.
    let out = run_topk(3, vec![
        vec![(1, 10, 2)],
        vec![(1, 10, 5)],
    ]);
    assert_eq!(out, vec![
        ((1, 10), 0, 2),
        ((1, 10), 1, 1),
    ]);
}

#[test]
fn duplicate_value_insert_ties_with_kth() {
    // (10, diff=1), (20, diff=1), (30, diff=1). k=3 → all emitted.
    // Insert another copy of 30 → (30, diff=2). Still top-3 by multiplicity:
    //   (10, 1) + (20, 1) + (30, 1) = 3. The extra copy of 30 is beyond k.
    let out = run_topk(3, vec![
        vec![(1, 10, 1), (1, 20, 1), (1, 30, 1)],
        vec![(1, 30, 1)],
    ]);
    // k=3: (10,1)=1 slot, (20,1)=1 slot, (30,2)→clamped to 1. No change in output.
    assert_eq!(out, vec![
        ((1, 10), 0, 1),
        ((1, 20), 0, 1),
        ((1, 30), 0, 1),
    ]);
}

// ─── Partial-order tests ────────────────────────────────────────────────────

fn pt(outer: u32, inner: u32) -> PT {
    Product::new(outer, inner)
}

#[test]
fn partial_order_top1_incomparable_times_then_join() {
    // v=3 at (1,0), v=3 at (0,1), v=2 at (1,1)
    //
    // At (1,0): only (v=3,t=(1,0)) visible → top-1 = v=3 (diff=1), emit +v=3
    // At (0,1): only (v=3,t=(0,1)) visible → top-1 = v=3 (diff=1), emit +v=3
    // At (1,1): all three visible. Input: v=2 (diff=1), v=3 (diff=2).
    //   Top-1 by multiplicity = v=2 (diff=1). Old output has v=3 (diff=2, from
    //   two prior times). Retract v=3 fully (-2), assert v=2 (+1).
    let out = run_topk_partial(1, vec![
        (
            2,
            vec![
                (1, 3, pt(1, 0), 1),
                (1, 3, pt(0, 1), 1),
                (1, 2, pt(1, 1), 1),
            ],
        ),
    ]);

    let mut expected = vec![
        ((1u64, 3u64), pt(1, 0), 1),
        ((1, 3), pt(0, 1), 1),
        ((1, 3), pt(1, 1), -2),
        ((1, 2), pt(1, 1), 1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}

#[test]
fn partial_order_top1_single_time() {
    let out = run_topk_partial(1, vec![
        (1, vec![(1, 42, pt(0, 0), 1)]),
    ]);
    assert_eq!(out, vec![((1, 42), pt(0, 0), 1)]);
}

#[test]
fn partial_order_top1_comparable_times() {
    // v=10 at (0,0), v=5 at (1,0).
    // At (0,0): top-1 = v=10.
    // At (1,0): both visible, top-1 = v=5. Retract v=10, emit v=5.
    let out = run_topk_partial(1, vec![
        (
            2,
            vec![
                (1, 10, pt(0, 0), 1),
                (1, 5, pt(1, 0), 1),
            ],
        ),
    ]);
    let mut expected = vec![
        ((1, 10), pt(0, 0), 1),
        ((1, 10), pt(1, 0), -1),
        ((1, 5), pt(1, 0), 1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}

#[test]
fn partial_order_retract_at_join_time() {
    // v=10 at (1,0), v=20 at (0,1). Incomparable.
    // At (1,0): top-1 = v=10.
    // At (0,1): top-1 = v=20.
    // At (1,1) (synthetic join): both visible → top-1 = v=10, retract v=20.
    let out = run_topk_partial(1, vec![
        (
            2,
            vec![
                (1, 10, pt(1, 0), 1),
                (1, 20, pt(0, 1), 1),
            ],
        ),
    ]);
    let mut expected = vec![
        ((1, 10), pt(1, 0), 1),
        ((1, 20), pt(0, 1), 1),
        ((1, 20), pt(1, 1), -1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}

#[test]
fn partial_order_three_way_incomparable() {
    // v=30 at (2,0), v=20 at (0,2), v=10 at (1,1)
    // Joins: (2,0)⊔(1,1)=(2,1), (0,2)⊔(1,1)=(1,2), (2,0)⊔(0,2)=(2,2)
    //
    // At (2,1): v=30 and v=10 visible → min=v=10, retract v=30
    // At (1,2): v=20 and v=10 visible → min=v=10, retract v=20
    // At (2,2): all visible → min=v=10 (no change from prior outputs)
    let out = run_topk_partial(1, vec![
        (
            3,
            vec![
                (1, 30, pt(2, 0), 1),
                (1, 20, pt(0, 2), 1),
                (1, 10, pt(1, 1), 1),
            ],
        ),
    ]);

    let mut expected = vec![
        ((1, 30), pt(2, 0), 1),
        ((1, 20), pt(0, 2), 1),
        ((1, 10), pt(1, 1), 1),
        ((1, 30), pt(2, 1), -1),
        ((1, 20), pt(1, 2), -1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}

#[test]
fn partial_order_retract_last_value() {
    // Insert v=5 at (0,0), then retract at (1,0). Nothing should remain.
    let out = run_topk_partial(1, vec![
        (1, vec![(1, 5, pt(0, 0), 1)]),
        (2, vec![(1, 5, pt(1, 0), -1)]),
    ]);
    let mut expected = vec![
        ((1, 5), pt(0, 0), 1),
        ((1, 5), pt(1, 0), -1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}

#[test]
fn partial_order_multi_key() {
    // Two keys, each with incomparable-time updates.
    let out = run_topk_partial(1, vec![
        (
            2,
            vec![
                (1, 10, pt(1, 0), 1),
                (1, 20, pt(0, 1), 1),
                (2, 99, pt(1, 0), 1),
                (2, 50, pt(0, 1), 1),
            ],
        ),
    ]);

    let mut expected = vec![
        // key 1: v=10 at (1,0), v=20 at (0,1). Join (1,1): min=v=10, retract v=20.
        ((1, 10), pt(1, 0), 1),
        ((1, 20), pt(0, 1), 1),
        ((1, 20), pt(1, 1), -1),
        // key 2: v=99 at (1,0), v=50 at (0,1). Join (1,1): min=v=50, retract v=99.
        ((2, 99), pt(1, 0), 1),
        ((2, 50), pt(0, 1), 1),
        ((2, 99), pt(1, 1), -1),
    ];
    expected.sort();
    assert_eq!(out, expected);
}
