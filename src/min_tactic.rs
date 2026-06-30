//! Lazy top-k ReduceTactic: walks cursors in value order and stops once K total
//! multiplicity is reached — never touching remaining values.
//!
//! Handles both total-order and partial-order timestamps. With partial-order
//! timestamps (e.g. Product<u32,u32>), incomparable times produce "synthetic
//! interesting times" via lattice joins that must also be evaluated. The lazy
//! top-k optimization still helps: even when re-walking at each interesting
//! time, we stop at K values rather than materializing all N.
//!
//! Complexity per changed key: O(T · (B·log(N/B) + K·B)) where T is the number
//! of interesting times (1 for total order), B the number of trace batches, N
//! the number of values, and K the top-k parameter.

use std::marker::PhantomData;

use timely::order::PartialOrder;
use timely::progress::frontier::Antichain;
use timely::progress::Timestamp;

use differential_dataflow::difference::{Abelian, IsZero, Monoid, Semigroup};
use differential_dataflow::lattice::Lattice;
use differential_dataflow::operators::arrange::{Arranged, TraceAgent};
use differential_dataflow::operators::reduce::{reduce_with_tactic, ReduceTactic};
use differential_dataflow::trace::cursor::cursor_list;
use differential_dataflow::trace::implementations::containers::BatchContainer;
use differential_dataflow::trace::{
    BatchCursor, BatchDiff, BatchKey, BatchValOwn,
    BatchReader, Builder, Cursor, Description, Navigable, Trace, TraceReader,
};
use differential_dataflow::Data;

// ─── public entry points ────────────────────────────────────────────────────

/// Construct a lazy top-k arrangement from an arranged input.
///
/// Works with both total-order and partial-order timestamps. For each key,
/// walks values in order and emits `(val, diff)` for the smallest values
/// whose combined multiplicity reaches `k`. Stops early — never touches
/// values beyond k.
pub fn top_k<'scope, Tr1, Bu, Tr2, P>(
    trace: Arranged<'scope, Tr1>,
    name: &str,
    k: usize,
    push: P,
) -> Arranged<'scope, TraceAgent<Tr2>>
where
    Tr1: TraceReader<Batch: Navigable> + 'static,
    Tr2: Trace<Batch: Navigable, Time = Tr1::Time> + 'static,
    BatchCursor<Tr1>: Cursor<Time = Tr1::Time>,
    for<'a> BatchCursor<Tr2>: Cursor<Key<'a> = BatchKey<'a, Tr1>, ValOwn: Data, Time = Tr2::Time>,
    BatchDiff<Tr1>: Abelian + Ord + From<i8>,
    BatchDiff<Tr2>: Abelian + From<i8> + Ord + From<BatchDiff<Tr1>>,
    BatchValOwn<Tr2>: From<BatchValOwn<Tr1>>,
    Tr1::Time: Lattice,
    Bu: Builder<Time = Tr2::Time, Output = Tr2::Batch, Input: Default> + 'static,
    P: FnMut(&mut Bu::Input, BatchKey<'_, Tr1>, &mut Vec<(BatchValOwn<Tr2>, Tr2::Time, BatchDiff<Tr2>)>) + 'static,
{
    let tactic = TopKTactic::<Tr1::Batch, Tr2::Batch, Bu, P>::new(k, push);
    reduce_with_tactic(trace, name, tactic)
}

/// Construct a lazy top-k arrangement (partial-order timestamps).
///
/// This is an alias for `top_k` — the unified implementation handles both
/// total-order and partial-order timestamps.
pub fn top_k_partial_order<'scope, Tr1, Bu, Tr2, P>(
    trace: Arranged<'scope, Tr1>,
    name: &str,
    k: usize,
    push: P,
) -> Arranged<'scope, TraceAgent<Tr2>>
where
    Tr1: TraceReader<Batch: Navigable> + 'static,
    Tr2: Trace<Batch: Navigable, Time = Tr1::Time> + 'static,
    BatchCursor<Tr1>: Cursor<Time = Tr1::Time>,
    for<'a> BatchCursor<Tr2>: Cursor<Key<'a> = BatchKey<'a, Tr1>, ValOwn: Data, Time = Tr2::Time>,
    BatchDiff<Tr1>: Abelian + Ord + From<i8>,
    BatchDiff<Tr2>: Abelian + From<i8> + Ord + From<BatchDiff<Tr1>>,
    BatchValOwn<Tr2>: From<BatchValOwn<Tr1>>,
    Tr1::Time: Lattice,
    Bu: Builder<Time = Tr2::Time, Output = Tr2::Batch, Input: Default> + 'static,
    P: FnMut(&mut Bu::Input, BatchKey<'_, Tr1>, &mut Vec<(BatchValOwn<Tr2>, Tr2::Time, BatchDiff<Tr2>)>) + 'static,
{
    top_k::<Tr1, Bu, Tr2, P>(trace, name, k, push)
}

/// Convenience: lazy_min is top_k with k=1.
pub fn lazy_min<'scope, Tr1, Bu, Tr2, P>(
    trace: Arranged<'scope, Tr1>,
    name: &str,
    push: P,
) -> Arranged<'scope, TraceAgent<Tr2>>
where
    Tr1: TraceReader<Batch: Navigable> + 'static,
    Tr2: Trace<Batch: Navigable, Time = Tr1::Time> + 'static,
    BatchCursor<Tr1>: Cursor<Time = Tr1::Time>,
    for<'a> BatchCursor<Tr2>: Cursor<Key<'a> = BatchKey<'a, Tr1>, ValOwn: Data, Time = Tr2::Time>,
    BatchDiff<Tr1>: Abelian + Ord + From<i8>,
    BatchDiff<Tr2>: Abelian + From<i8> + Ord + From<BatchDiff<Tr1>>,
    BatchValOwn<Tr2>: From<BatchValOwn<Tr1>>,
    Tr1::Time: Lattice,
    Bu: Builder<Time = Tr2::Time, Output = Tr2::Batch, Input: Default> + 'static,
    P: FnMut(&mut Bu::Input, BatchKey<'_, Tr1>, &mut Vec<(BatchValOwn<Tr2>, Tr2::Time, BatchDiff<Tr2>)>) + 'static,
{
    top_k::<Tr1, Bu, Tr2, P>(trace, name, 1, push)
}

// ─── TopKTactic ─────────────────────────────────────────────────────────────

pub struct TopKTactic<B1, B2, Bu, P>
where
    B1: BatchReader + Navigable,
    B2: BatchReader<Time = B1::Time> + Navigable,
    B1::Cursor: Cursor<Time = B1::Time>,
    for<'a> B2::Cursor: Cursor<Key<'a> = <B1::Cursor as Cursor>::Key<'a>, ValOwn: Data, Time = B1::Time>,
{
    k: usize,
    push: P,

    pending_keys: <B1::Cursor as Cursor>::KeyContainer,
    pending_time: <B1::Cursor as Cursor>::TimeContainer,
    next_pending_keys: <B1::Cursor as Cursor>::KeyContainer,
    next_pending_time: <B1::Cursor as Cursor>::TimeContainer,

    output_upper: Antichain<B1::Time>,
    output_lower: Antichain<B1::Time>,

    // Scratch vecs reused across keys to avoid per-key allocation.
    interesting_times: Vec<B1::Time>,
    batch_times: Vec<B1::Time>,
    emitted_output: Vec<(<B2::Cursor as Cursor>::ValOwn, B1::Time, <B2::Cursor as Cursor>::Diff)>,
    deferred_times: Vec<B1::Time>,

    _marker: PhantomData<Bu>,
}

impl<B1, B2, Bu, P> TopKTactic<B1, B2, Bu, P>
where
    B1: BatchReader + Navigable,
    B2: BatchReader<Time = B1::Time> + Navigable,
    B1::Cursor: Cursor<Time = B1::Time>,
    for<'a> B2::Cursor: Cursor<Key<'a> = <B1::Cursor as Cursor>::Key<'a>, ValOwn: Data, Time = B1::Time>,
{
    pub fn new(k: usize, push: P) -> Self {
        TopKTactic {
            k,
            push,
            pending_keys: <B1::Cursor as Cursor>::KeyContainer::with_capacity(0),
            pending_time: <B1::Cursor as Cursor>::TimeContainer::with_capacity(0),
            next_pending_keys: <B1::Cursor as Cursor>::KeyContainer::with_capacity(0),
            next_pending_time: <B1::Cursor as Cursor>::TimeContainer::with_capacity(0),
            output_upper: Antichain::from_elem(<B1::Time as Timestamp>::minimum()),
            output_lower: Antichain::from_elem(<B1::Time as Timestamp>::minimum()),
            interesting_times: Vec::new(),
            batch_times: Vec::new(),
            emitted_output: Vec::new(),
            deferred_times: Vec::new(),
            _marker: PhantomData,
        }
    }
}

impl<B1, B2, Bu, P> ReduceTactic<B1, B2> for TopKTactic<B1, B2, Bu, P>
where
    B1: BatchReader + Navigable,
    B2: BatchReader<Time = B1::Time> + Navigable,
    B1::Cursor: Cursor<Time = B1::Time>,
    for<'a> B2::Cursor: Cursor<Key<'a> = <B1::Cursor as Cursor>::Key<'a>, ValOwn: Data, Time = B1::Time>,
    <B1::Cursor as Cursor>::Diff: Abelian + Ord + From<i8>,
    <B2::Cursor as Cursor>::Diff: Abelian + From<i8> + Ord + From<<B1::Cursor as Cursor>::Diff>,
    <B2::Cursor as Cursor>::ValOwn: From<<B1::Cursor as Cursor>::ValOwn>,
    B1::Time: Lattice,
    Bu: Builder<Time = B1::Time, Output = B2, Input: Default>,
    P: FnMut(
        &mut Bu::Input,
        <B1::Cursor as Cursor>::Key<'_>,
        &mut Vec<(<B2::Cursor as Cursor>::ValOwn, B1::Time, <B2::Cursor as Cursor>::Diff)>,
    ),
{
    fn retire(
        &mut self,
        source_batches: Vec<B1>,
        output_batches: Vec<B2>,
        input_batches: Vec<B1>,
        lower: &Antichain<B1::Time>,
        upper: &Antichain<B1::Time>,
        held: &Antichain<B1::Time>,
    ) -> (Vec<(B1::Time, B2)>, Antichain<B1::Time>) {
        if !held.elements().iter().any(|time| !upper.less_equal(time)) {
            return (Vec::new(), held.clone());
        }

        let (mut source_cursor, ref source_storage) = cursor_list(source_batches);
        let (mut output_cursor, ref output_storage) = cursor_list(output_batches);
        let (mut batch_cursor, ref batch_storage) = cursor_list(input_batches);

        let mut buffers: Vec<(B1::Time, Vec<(<B2::Cursor as Cursor>::ValOwn, B1::Time, <B2::Cursor as Cursor>::Diff)>)> = Vec::new();
        let mut builders: Vec<Bu> = Vec::new();
        for time in held.elements().iter() {
            buffers.push((time.clone(), Vec::new()));
            builders.push(Bu::new());
        }
        let mut builder_input = Bu::Input::default();

        // ── merge-walk: process keys from both the new batch and pending list ──
        let mut pending_pos = 0;
        while batch_cursor.key_valid(batch_storage) || pending_pos < self.pending_keys.len() {
            let pending_key = self.pending_keys.get(pending_pos);
            let batch_key = batch_cursor.get_key(batch_storage);
            let key = match (pending_key, batch_key) {
                (Some(k1), Some(k2)) => std::cmp::min(k1, k2),
                (Some(k1), None) => k1,
                (None, Some(k2)) => k2,
                (None, None) => unreachable!(),
            };

            // ── collect interesting times for this key from the pending list ──
            let prior_pos = pending_pos;
            self.interesting_times.clear();
            while self.pending_keys.get(pending_pos) == Some(key) {
                let t = <B1::Cursor as Cursor>::owned_time(self.pending_time.index(pending_pos));
                if !upper.less_equal(&t) {
                    self.interesting_times.push(t);
                }
                pending_pos += 1;
            }
            self.interesting_times.sort();
            self.interesting_times.dedup();

            let has_batch = batch_cursor.get_key(batch_storage) == Some(key);
            if !has_batch && self.interesting_times.is_empty() {
                for pos in prior_pos..pending_pos {
                    self.next_pending_keys.push_ref(self.pending_keys.index(pos));
                    self.next_pending_time.push_ref(self.pending_time.index(pos));
                }
                continue;
            }

            // ── collect all times from the batch for this key ──
            self.batch_times.clear();
            if has_batch {
                batch_cursor.seek_key(batch_storage, key);
                if batch_cursor.get_key(batch_storage) == Some(key) {
                    batch_cursor.rewind_vals(batch_storage);
                    while batch_cursor.get_val(batch_storage).is_some() {
                        batch_cursor.map_times(batch_storage, |t, _d| {
                            self.batch_times.push(<B1::Cursor as Cursor>::owned_time(t));
                        });
                        batch_cursor.step_val(batch_storage);
                    }
                }
                self.batch_times.sort();
                self.batch_times.dedup();
                batch_cursor.seek_key(batch_storage, key);
            }

            // ── add batch times as interesting, generate synthetic join times ──
            for t in self.batch_times.iter() {
                if !upper.less_equal(t) && !self.interesting_times.contains(t) {
                    self.interesting_times.push(t.clone());
                }
            }
            add_synthetic_join_times(
                &mut self.interesting_times, &self.batch_times, upper,
            );

            // ── evaluate top-k at each interesting time ──
            self.emitted_output.clear();
            self.deferred_times.clear();

            for eval_time in self.interesting_times.iter() {
                if upper.less_equal(eval_time) {
                    self.deferred_times.push(eval_time.clone());
                    continue;
                }

                let new_topk = lazy_find_topk(
                    &mut source_cursor, source_storage,
                    &mut batch_cursor, batch_storage,
                    key, eval_time, self.k,
                );

                let old_topk = find_output_values_with_pending(
                    &mut output_cursor, output_storage,
                    &self.emitted_output,
                    key, eval_time,
                );

                let cap_idx = buffers.iter().rev()
                    .position(|(t, _)| t.less_equal(eval_time))
                    .map(|i| buffers.len() - 1 - i);

                if let Some(idx) = cap_idx {
                    let prior_len = buffers[idx].1.len();
                    emit_topk_diff::<B1::Cursor, B2::Cursor>(
                        &old_topk, &new_topk, eval_time, &mut buffers[idx].1,
                    );
                    for diff_entry in &buffers[idx].1[prior_len..] {
                        self.emitted_output.push(diff_entry.clone());
                    }
                }

                // Generate more synthetic times from batch × eval_time.
                for bt in self.batch_times.iter() {
                    if !bt.less_equal(eval_time) && !eval_time.less_equal(bt) {
                        let joined = eval_time.join(bt);
                        if upper.less_equal(&joined) {
                            self.deferred_times.push(joined);
                        }
                    }
                }
            }

            if has_batch { batch_cursor.step_key(batch_storage); }

            // ── carry forward pending times beyond upper ──
            for pos in prior_pos..pending_pos {
                let t = <B1::Cursor as Cursor>::owned_time(self.pending_time.index(pos));
                if upper.less_equal(&t) {
                    self.next_pending_keys.push_ref(self.pending_keys.index(pos));
                    self.next_pending_time.push_own(&t);
                }
            }
            self.deferred_times.sort();
            self.deferred_times.dedup();
            for t in self.deferred_times.drain(..) {
                self.next_pending_keys.push_ref(key);
                self.next_pending_time.push_own(&t);
            }

            // ── push output diffs to builders ──
            for index in 0..buffers.len() {
                buffers[index].1.sort_by(|x, y| x.0.cmp(&y.0));
                (self.push)(&mut builder_input, key, &mut buffers[index].1);
                buffers[index].1.clear();
                builders[index].push(&mut builder_input);
            }
        }

        let produced = build_output_batches::<B1, B2, Bu>(
            &mut self.output_lower, &mut self.output_upper,
            lower, upper, held, builders,
        );

        self.pending_keys.clear();
        std::mem::swap(&mut self.next_pending_keys, &mut self.pending_keys);
        self.pending_time.clear();
        std::mem::swap(&mut self.next_pending_time, &mut self.pending_time);

        let frontier = compute_frontier::<B1>(&self.pending_time);
        (produced, frontier)
    }
}

// ─── helpers ────────────────────────────────────────────────────────────────

/// For each pair of incomparable times (one from interesting_times, one from
/// batch_times), compute their lattice join and add it to interesting_times.
fn add_synthetic_join_times<T: Lattice + Ord>(
    interesting_times: &mut Vec<T>,
    batch_times: &[T],
    upper: &Antichain<T>,
) {
    let base_len = interesting_times.len();
    for i in 0..base_len {
        for bt in batch_times.iter() {
            if !bt.less_equal(&interesting_times[i]) && !interesting_times[i].less_equal(bt) {
                let joined = interesting_times[i].join(bt);
                if !upper.less_equal(&joined) {
                    interesting_times.push(joined);
                }
            }
        }
    }
    interesting_times.sort();
    interesting_times.dedup();
}

/// Walk source + batch cursors in value order for a key, collecting values with
/// positive consolidated diff until K total multiplicity is reached. The last
/// value's diff may be clamped so total multiplicity equals exactly K.
fn lazy_find_topk<'a, C>(
    source_cursor: &mut C,
    source_storage: &'a C::Storage,
    batch_cursor: &mut C,
    batch_storage: &'a C::Storage,
    key: C::Key<'a>,
    eval_time: &C::Time,
    k: usize,
) -> Vec<(C::ValOwn, C::Diff)>
where
    C: Cursor,
    C::Diff: Abelian + Ord + From<i8>,
{
    source_cursor.seek_key(source_storage, key);
    let source_has_key = source_cursor.get_key(source_storage) == Some(key);
    if source_has_key { source_cursor.rewind_vals(source_storage); }

    batch_cursor.seek_key(batch_storage, key);
    let batch_has_key = batch_cursor.get_key(batch_storage) == Some(key);
    if batch_has_key { batch_cursor.rewind_vals(batch_storage); }

    let mut result = Vec::with_capacity(k);
    let mut remaining = diff_from_usize::<C::Diff>(k);
    let zero = C::Diff::zero();

    loop {
        if remaining <= zero { break; }

        let source_val = if source_has_key { source_cursor.get_val(source_storage) } else { None };
        let batch_val = if batch_has_key { batch_cursor.get_val(batch_storage) } else { None };

        let val = match (source_val, batch_val) {
            (Some(a), Some(b)) => std::cmp::min(a, b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };

        let mut consolidated_diff = C::Diff::zero();

        if source_val == Some(val) {
            source_cursor.map_times(source_storage, |t, d| {
                let t = C::owned_time(t);
                if t.less_equal(eval_time) {
                    consolidated_diff.plus_equals(&C::owned_diff(d));
                }
            });
            source_cursor.step_val(source_storage);
        }
        if batch_val == Some(val) {
            batch_cursor.map_times(batch_storage, |t, d| {
                let t = C::owned_time(t);
                if t.less_equal(eval_time) {
                    consolidated_diff.plus_equals(&C::owned_diff(d));
                }
            });
            batch_cursor.step_val(batch_storage);
        }

        if consolidated_diff > zero {
            let clamped = std::cmp::min(consolidated_diff, remaining.clone());
            let mut neg_clamped = clamped.clone();
            neg_clamped.negate();
            remaining.plus_equals(&neg_clamped);
            result.push((C::owned_val(val), clamped));
        }
    }

    result
}

/// Build a Diff value equal to `n` by summing `n` ones. O(n), fine for small k.
fn diff_from_usize<D: Monoid + From<i8>>(n: usize) -> D {
    let one = D::from(1i8);
    let mut result = D::zero();
    for _ in 0..n {
        result.plus_equals(&one);
    }
    result
}

/// Consolidate all (value, diff) pairs in the output trace for a key at
/// eval_time, augmented with pending diffs emitted earlier in the current
/// retire() call. Returns all values with non-zero consolidated diff.
fn find_output_values_with_pending<'a, C>(
    cursor: &mut C,
    storage: &'a C::Storage,
    pending_diffs: &[(C::ValOwn, C::Time, C::Diff)],
    key: C::Key<'a>,
    eval_time: &C::Time,
) -> Vec<(C::ValOwn, C::Diff)>
where
    C: Cursor,
    C::Diff: Monoid + Ord,
    C::ValOwn: Ord,
{
    let mut val_diffs: Vec<(C::ValOwn, C::Diff)> = Vec::new();

    cursor.seek_key(storage, key);
    if cursor.get_key(storage) == Some(key) {
        cursor.rewind_vals(storage);
        while let Some(val) = cursor.get_val(storage) {
            let mut total = C::Diff::zero();
            cursor.map_times(storage, |t, d| {
                let t = C::owned_time(t);
                if t.less_equal(eval_time) {
                    total.plus_equals(&C::owned_diff(d));
                }
            });
            if !total.is_zero() {
                val_diffs.push((C::owned_val(val), total));
            }
            cursor.step_val(storage);
        }
    }

    for (val, time, diff) in pending_diffs {
        if time.less_equal(eval_time) {
            if let Some(entry) = val_diffs.iter_mut().find(|(v, _)| v == val) {
                entry.1.plus_equals(diff);
            } else {
                val_diffs.push((val.clone(), diff.clone()));
            }
        }
    }

    val_diffs.sort_by(|a, b| a.0.cmp(&b.0));
    val_diffs.into_iter()
        .filter(|(_, d)| !d.is_zero())
        .collect()
}

/// Compute the diff between old and new top-k (value, multiplicity) sets.
/// For each value, emits the net change in multiplicity.
fn emit_topk_diff<C1, C2>(
    old_topk: &[(<C2 as Cursor>::ValOwn, <C2 as Cursor>::Diff)],
    new_topk: &[(<C1 as Cursor>::ValOwn, <C1 as Cursor>::Diff)],
    time: &C1::Time,
    output: &mut Vec<(<C2 as Cursor>::ValOwn, C1::Time, <C2 as Cursor>::Diff)>,
)
where
    C1: Cursor,
    C2: Cursor<Time = C1::Time>,
    <C2 as Cursor>::Diff: Abelian + From<i8>,
    <C1 as Cursor>::Diff: Clone,
    <C2 as Cursor>::ValOwn: From<<C1 as Cursor>::ValOwn>,
    <C2 as Cursor>::Diff: From<<C1 as Cursor>::Diff>,
{
    for (old_val, old_diff) in old_topk {
        if let Some((_nv, new_diff)) = new_topk.iter().find(|(v, _)| {
            <C2 as Cursor>::ValOwn::from(v.clone()) == *old_val
        }) {
            let new_out_diff: <C2 as Cursor>::Diff = <C2 as Cursor>::Diff::from(new_diff.clone());
            let mut delta = new_out_diff;
            let mut neg_old = old_diff.clone();
            neg_old.negate();
            delta.plus_equals(&neg_old);
            if !delta.is_zero() {
                output.push((old_val.clone(), time.clone(), delta));
            }
        } else {
            let mut neg = old_diff.clone();
            neg.negate();
            output.push((old_val.clone(), time.clone(), neg));
        }
    }
    for (new_val, new_diff) in new_topk {
        let converted = <C2 as Cursor>::ValOwn::from(new_val.clone());
        if !old_topk.iter().any(|(v, _)| *v == converted) {
            output.push((converted, time.clone(), <C2 as Cursor>::Diff::from(new_diff.clone())));
        }
    }
}

/// Build output batches from builders.
fn build_output_batches<B1, B2, Bu>(
    output_lower: &mut Antichain<B1::Time>,
    output_upper: &mut Antichain<B1::Time>,
    lower: &Antichain<B1::Time>,
    upper: &Antichain<B1::Time>,
    held: &Antichain<B1::Time>,
    mut builders: Vec<Bu>,
) -> Vec<(B1::Time, B2)>
where
    B1: BatchReader,
    B2: BatchReader<Time = B1::Time>,
    Bu: Builder<Time = B1::Time, Output = B2>,
{
    let mut produced = Vec::new();

    output_lower.clear();
    output_lower.extend(lower.borrow().iter().cloned());

    for (index, builder) in builders.drain(..).enumerate() {
        output_upper.clear();
        output_upper.extend(upper.borrow().iter().cloned());
        for time in &held.elements()[index + 1..] {
            output_upper.insert_ref(time);
        }

        if output_upper.borrow() != output_lower.borrow() {
            let description = Description::new(
                output_lower.clone(),
                output_upper.clone(),
                Antichain::from_elem(<B1::Time as Timestamp>::minimum()),
            );
            let batch = builder.done(description);
            produced.push((held.elements()[index].clone(), batch));

            output_lower.clear();
            output_lower.extend(output_upper.borrow().iter().cloned());
        }
    }

    produced
}

/// Compute the frontier of pending times.
fn compute_frontier<B1>(pending_time: &<B1::Cursor as Cursor>::TimeContainer) -> Antichain<B1::Time>
where
    B1: BatchReader + Navigable,
    B1::Cursor: Cursor<Time = B1::Time>,
{
    let mut frontier = Antichain::<B1::Time>::new();
    let mut owned_time = <B1::Time as Timestamp>::minimum();
    for pos in 0..pending_time.len() {
        <B1::Cursor as Cursor>::clone_time_onto(pending_time.index(pos), &mut owned_time);
        frontier.insert_ref(&owned_time);
    }
    frontier
}
