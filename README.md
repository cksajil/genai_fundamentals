# genai_fundamentals

From-scratch implementations of the pieces that make up modern language and speech
systems. Every piece is small enough to read in one sitting, written without copying a
reference implementation, and covered by tests that include at least one property the
maths forces to be true.

The goal is not another library. It is to be able to open any part of a transformer or a
speech front end and say exactly what each line does and why it is there.

## Why from scratch

A working pipeline can be assembled without understanding it. Rewriting each component
against a test that fails when the idea is wrong leaves no room for that. Where a
component already exists in NumPy, PyTorch or JAX, the test compares against it.

## Layout

| Folder | What is in it | Built on |
| --- | --- | --- |
| `tokenizer/` | Vocabulary lookup, encode and decode, special tokens | — |
| `minigpt/` | Transformer internals: causal masking, attention | JAX |
| `frontend/` | Speech front end: vector norms, frame RMS, energy gating, hangover | NumPy |
| `scorer/` | Evaluation metrics for ASR and generated text | — |

Each module keeps its tests beside the code, as `test_<module>.py`.

## Status

| Component | File | Tests |
| --- | --- | --- |
| Vector norms (L1, L2, L∞, unit) | `frontend/norms.py` | 8 passing |
| Frame RMS and dB conversion | `frontend/frame_rms.py` | 17 passing |
| Energy gate, threshold mask | `frontend/energy_gate.py` | 7 passing |
| Hangover | `frontend/energy_gate.py` | 9 passing |
| Error types for edit distance | `scorer/errors.py` | 9 passing |
| Causal mask | `minigpt/mask.py` | passing |
| Vocabulary and lookup | `tokenizer/vocab.py` | in progress |
| `prompt_cache/` | Prompt caching: shared prefix length | — |
| Shared prefix length | `prompt_cache/shared_prefix.py` | 7 passing |

Components are added one at a time; an entry appears here only once its tests pass.

## Running the tests

```bash
pip install pytest numpy jax
python -m pytest -q
```

A single module:

```bash
python -m pytest frontend/test_norms.py -q
```

## Notes on scope

These are teaching-grade implementations: clear over fast, no batching tricks, no fused
kernels. They are meant to be read, tested and reasoned about, not deployed.

## Author

Sajil C K — [intuitivetutorial.com](https://intuitivetutorial.com) ·
[LinkedIn](https://linkedin.com/in/sajilck) · [GitHub](https://github.com/cksajil)
