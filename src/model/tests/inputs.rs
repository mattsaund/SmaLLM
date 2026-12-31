//! What goes into each matrix, which importance matrices are made of.

use super::*;

/// Every matrix of the layers meets the rows that the definition of the model gives
/// it, however many tokens and threads there are at once.
#[test]
fn inputs_are_those_of_the_oracle() {
    let mut specs: Vec<TinyModel> = ARCHS
        .iter()
        .map(|arch| TinyModel::new(arch, TensorType::F32))
        .collect();
    specs.extend(mamba_models(TensorType::F32));
    let (compared, skipped) = (AtomicUsize::new(0), AtomicUsize::new(0));
    on_every_core(&specs, |spec| {
        let model = load(spec);
        let expected = oracle::inputs(&model, &PROMPT);
        assert!(!expected.is_empty());
        for (threads, batch) in [(1, 1), (1, 4), (3, 32)] {
            let mut session = session(&model, threads, batch, None);
            assert!(session.add_up_inputs(true).is_none());
            session.eval_some(&PROMPT, &[], |_, _| {}).unwrap();
            let mut inputs = session.add_up_inputs(false).unwrap();
            for (name, place) in matrices(&model) {
                // Two experts of GroveMoE may stand for one chunk. It reads the token
                // once for both here, and twice there.
                if name.contains("_chexps.") {
                    continue;
                }
                let what = format!("{} {name}, batches of {batch}", spec.arch);
                let (got, met) = (inputs.take(place), expected.get(&place));
                let (Some(got), Some(met)) = (&got, met) else {
                    // The oracle multiplies by some matrices in ways of its own.
                    assert!(met.is_none(), "{what} was not measured");
                    skipped.fetch_add(usize::from(got.is_some()), Ordering::Relaxed);
                    continue;
                };
                compared.fetch_add(1, Ordering::Relaxed);
                assert_eq!(got.rows, met.rows, "{what}");
                for (got, expected) in [(&got.values, &met.values), (&got.squares, &met.squares)] {
                    let got: Vec<f32> = got.iter().map(|sum| *sum as f32).collect();
                    let error = relative_error(&got, expected);
                    assert!(error < 1e-3, "{what}: error {error}");
                }
            }
        }
    });
    let (compared, skipped) = (compared.into_inner(), skipped.into_inner());
    assert!(compared > 8 * skipped, "{compared} compared, {skipped} not");
}

/// The matrices of the layers: the names of their tensors, and where they begin.
/// Those of experts are in one tensor.
fn matrices(model: &Model) -> Vec<(String, usize)> {
    let tensors = model.gguf().tensors().iter();
    let tensors = tensors.filter(|tensor| tensor.name.starts_with("blk.") && tensor.dims.len() > 1);
    tensors
        .flat_map(|tensor| {
            let count = tensor.dims[2..].iter().product::<usize>();
            let place = move |index| tensor.offset + index * (tensor.size / count);
            (0..count).map(move |index| (tensor.name.clone(), place(index)))
        })
        .collect()
}
