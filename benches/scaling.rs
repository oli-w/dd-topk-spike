//! Scaling benchmark: proves that lazy top-k is O(B·log(N/B) + K·B) per changed
//! key, not O(N) like the standard reduce_abelian path.
//!
//! Strategy: for a single key, insert N values, then measure the time to process
//! a single update that changes the min. If our tactic is truly lazy, growing N
//! should barely affect the update time. If it were O(N), it would scale linearly.
//!
//! Run with: cargo bench --bench scaling

use std::time::Instant;

use differential_dataflow::input::Input;
use differential_dataflow::operators::arrange::{Arranged, TraceAgent};
use differential_dataflow::trace::implementations::{ValBuilder, ValSpine};

fn bench_lazy_min(n: usize) -> std::time::Duration {
    timely::execute_directly(move |worker| {
        let (mut input, probe) = worker.dataflow::<u32, _, _>(|scope| {
            let (input, edges) = scope.new_collection::<_, i32>();
            let arranged = edges.arrange_by_key();

            let lazy: Arranged<'_, TraceAgent<ValSpine<u64, u64, u32, i32>>> = {
                dd_topk_spike::min_tactic::lazy_min::<_, ValBuilder<u64, u64, u32, i32>, _, _>(
                    arranged,
                    "LazyMin",
                    |container: &mut Vec<((u64, u64), u32, i32)>, key: &u64, updates: &mut Vec<(u64, u32, i32)>| {
                        for (val, time, diff) in updates.drain(..) {
                            container.push(((*key, val), time, diff));
                        }
                    },
                )
            };

            use timely::dataflow::operators::Probe;
            let (probe, _) = lazy.as_collection(|k, v| (*k, *v)).probe();
            (input, probe)
        });

        for v in 1..=(n as u64) {
            input.update((0u64, v), 1);
        }
        input.advance_to(1);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        let start = Instant::now();
        input.update((0u64, 0u64), 1);
        input.advance_to(2);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));
        start.elapsed()
    })
}

fn bench_baseline(n: usize) -> std::time::Duration {
    timely::execute_directly(move |worker| {
        let (mut input, probe) = worker.dataflow::<u32, _, _>(|scope| {
            let (input, edges) = scope.new_collection::<_, i32>();
            let arranged = edges.arrange_by_key();

            let baseline = arranged.reduce_abelian::<_, ValBuilder<_, _, _, _>, ValSpine<_, _, _, _>, _>(
                "Baseline",
                |_key, input: &[(&u64, i32)], output: &mut Vec<(u64, i32)>| {
                    for &(val, diff) in input.iter() {
                        if diff > 0 {
                            output.push((*val, 1));
                            return;
                        }
                    }
                },
                |container, key, updates| {
                    for (val, time, diff) in updates.drain(..) {
                        container.push(((*key, val), time, diff));
                    }
                },
            );

            use timely::dataflow::operators::Probe;
            let (probe, _) = baseline.as_collection(|k, v| (*k, *v)).probe();
            (input, probe)
        });

        for v in 1..=(n as u64) {
            input.update((0u64, v), 1);
        }
        input.advance_to(1);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        let start = Instant::now();
        input.update((0u64, 0u64), 1);
        input.advance_to(2);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));
        start.elapsed()
    })
}

fn main() {
    let sizes = [1_000, 10_000, 100_000, 1_000_000];
    let warmup_iters = 1;
    let measure_iters = 5;

    println!();
    println!("{:>10} {:>15} {:>15} {:>10}", "N", "baseline", "lazy_min", "speedup");
    println!("{:-<55}", "");

    for &n in &sizes {
        for _ in 0..warmup_iters {
            bench_lazy_min(n);
            bench_baseline(n);
        }

        let mut baseline_total = std::time::Duration::ZERO;
        let mut lazy_total = std::time::Duration::ZERO;

        for _ in 0..measure_iters {
            baseline_total += bench_baseline(n);
            lazy_total += bench_lazy_min(n);
        }

        let baseline_avg = baseline_total / measure_iters as u32;
        let lazy_avg = lazy_total / measure_iters as u32;
        let speedup = if lazy_avg.as_nanos() > 0 {
            baseline_avg.as_nanos() as f64 / lazy_avg.as_nanos() as f64
        } else {
            f64::NAN
        };

        println!(
            "{:>10} {:>12.1?} {:>12.1?} {:>9.1}x",
            n, baseline_avg, lazy_avg, speedup,
        );
    }

    println!();
    println!("--- Scaling ratios (how update time grows with N) ---");
    println!("If baseline is O(N): ratio ≈ N_ratio. If lazy is O(log N): ratio ≈ 1.");
    println!();
    println!("{:>15} {:>15} {:>15}", "N→2N", "baseline", "lazy_min");
    println!("{:-<48}", "");

    let scale_sizes = [10_000usize, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000];
    let mut prev_baseline: Option<u128> = None;
    let mut prev_lazy: Option<u128> = None;
    let mut prev_n = 0;

    for &n in &scale_sizes {
        let mut b = std::time::Duration::ZERO;
        let mut l = std::time::Duration::ZERO;
        for _ in 0..measure_iters {
            b += bench_baseline(n);
            l += bench_lazy_min(n);
        }
        let b_avg = b.as_nanos() / measure_iters as u128;
        let l_avg = l.as_nanos() / measure_iters as u128;

        if let (Some(pb), Some(pl)) = (prev_baseline, prev_lazy) {
            if pb > 0 && pl > 0 {
                let n_ratio = n as f64 / prev_n as f64;
                let b_ratio = b_avg as f64 / pb as f64;
                let l_ratio = l_avg as f64 / pl as f64;
                println!(
                    "{:>7}→{:<7} {:>10.2}x {:>14.2}x    (N grew {:.1}x)",
                    prev_n, n, b_ratio, l_ratio, n_ratio,
                );
            }
        }

        prev_baseline = Some(b_avg);
        prev_lazy = Some(l_avg);
        prev_n = n;
    }
}
