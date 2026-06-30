mod min_tactic;

use differential_dataflow::input::Input;
use differential_dataflow::operators::arrange::{Arranged, TraceAgent};
use differential_dataflow::trace::implementations::{ValBuilder, ValSpine};

fn main() {
    timely::execute_from_args(std::env::args(), move |worker| {
        let index = worker.index();

        let (mut input, probe) = worker.dataflow::<u32, _, _>(|scope| {
            let (input, edges) = scope.new_collection::<_, i32>();

            let arranged = edges.arrange_by_key();
            let arranged2 = arranged.clone();
            let arranged3 = arranged.clone();

            // --- baseline: standard reduce_abelian (materializes all values) ---
            let baseline = {
                arranged.reduce_abelian::<_, ValBuilder<_, _, _, _>, ValSpine<_, _, _, _>, _>(
                    "MinBaseline",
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
                )
            };

            // --- lazy min (top-1) via ReduceTactic ---
            let lazy: Arranged<'_, TraceAgent<ValSpine<u64, u64, u32, i32>>> = {
                min_tactic::lazy_min::<_, ValBuilder<u64, u64, u32, i32>, _, _>(
                    arranged2,
                    "LazyMin",
                    |container: &mut Vec<((u64, u64), u32, i32)>, key: &u64, updates: &mut Vec<(u64, u32, i32)>| {
                        for (val, time, diff) in updates.drain(..) {
                            container.push(((*key, val), time, diff));
                        }
                    },
                )
            };

            // --- top-3 via ReduceTactic ---
            let top3: Arranged<'_, TraceAgent<ValSpine<u64, u64, u32, i32>>> = {
                min_tactic::top_k::<_, ValBuilder<u64, u64, u32, i32>, _, _>(
                    arranged3,
                    "Top3",
                    3,
                    |container: &mut Vec<((u64, u64), u32, i32)>, key: &u64, updates: &mut Vec<(u64, u32, i32)>| {
                        for (val, time, diff) in updates.drain(..) {
                            container.push(((*key, val), time, diff));
                        }
                    },
                )
            };

            let (probe, _) = baseline
                .as_collection(|k, v| (*k, *v))
                .inspect(move |x| {
                    if index == 0 { println!("  baseline: {:?}", x); }
                })
                .probe();

            lazy
                .as_collection(|k, v| (*k, *v))
                .inspect(move |x| {
                    if index == 0 { println!("  lazy_min: {:?}", x); }
                })
                .probe_with(&mut probe.clone());

            top3
                .as_collection(|k, v| (*k, *v))
                .inspect(move |x| {
                    if index == 0 { println!("     top-3: {:?}", x); }
                })
                .probe_with(&mut probe.clone());

            (input, probe)
        });

        if index == 0 { println!("=== Round 0: initial data ==="); }

        input.update((1u64, 10u64), 1);
        input.update((1, 20), 1);
        input.update((1, 30), 1);
        input.update((1, 40), 1);
        input.update((1, 50), 1);
        input.update((2, 5), 1);
        input.update((2, 15), 1);

        input.advance_to(1);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        if index == 0 { println!("\n=== Round 1: remove the current min for key 1 ==="); }

        input.update((1, 10), -1);
        input.advance_to(2);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        if index == 0 { println!("\n=== Round 2: insert a new smallest value for key 1 ==="); }

        input.update((1, 5), 1);
        input.advance_to(3);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        if index == 0 { println!("\n=== Round 3: remove all values for key 2 ==="); }

        input.update((2, 5), -1);
        input.update((2, 15), -1);
        input.advance_to(4);
        input.flush();
        worker.step_while(|| probe.less_than(input.time()));

        if index == 0 {
            println!("\nDone. baseline and lazy_min should match.");
            println!("top-3 should show the 3 smallest values per key.");
        }

    }).unwrap();
}
