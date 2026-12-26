import numpy as np, tempfile, os
from gguf import GGUFWriter, GGUFReader
from gguf.constants import GGMLQuantizationType as T
from gguf.quants import quant_shape_to_byte_shape
from core.gguf_backend import load_gguf_vocab, prune_gguf, verify_gguf

V = 64
E = 256


def build(p):
    w = GGUFWriter(p, "qwen4exp")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(V)])
    w.add_array("tokenizer.ggml.token_type", [1] * V)
    w.add_array("tokenizer.ggml.scores", [0.1] * V)
    w.add_array("tokenizer.ggml.merges", ["t0 t1"])
    w.add_uint32("tokenizer.ggml.eos_token_id", V - 1)
    w.add_uint32("qwen4exp.ple.eos_token_id", V - 1)

    # vocab tensors: logical (V, E) -> byte shape (V, E/256*144)
    q = np.arange(V * 144, dtype=np.uint8).reshape(V, 144)
    w.add_tensor("token_embd.weight", q, raw_shape=(V, 144), raw_dtype=T.Q4_K)
    w.add_tensor("output.weight", q.copy(), raw_shape=(V, 144), raw_dtype=T.Q4_K)

    # float non-vocab: logical (3, E) -> byte (3, E*4)
    f = np.arange(3 * E, dtype=np.float32).view(np.uint8).reshape(3, E * 4)
    w.add_tensor("blk.0.attn_q.weight", f, raw_shape=(3, E * 4), raw_dtype=T.F32)

    # Q8_0 non-vocab: logical (8, 256) -> byte shape from the library table
    bs = quant_shape_to_byte_shape((8, 256), T.Q8_0)
    k = np.arange(int(np.prod(bs)), dtype=np.uint8).reshape(bs)
    w.add_tensor("blk.0.attn_k.weight", k, raw_shape=bs, raw_dtype=T.Q8_0)

    w.write_header_to_file(); w.write_kv_data_to_file()
    w.write_tensors_to_file(); w.close()


d = tempfile.mkdtemp()
src, dst = os.path.join(d, "m.gguf"), os.path.join(d, "o.gguf")
build(src)

ref = {t.name: bytes(np.frombuffer(t.data[t.data_offset:t.data_offset + t.n_bytes], np.uint8))
       for t in GGUFReader(src).tensors}

data = load_gguf_vocab(src)
print("vocab", data["n_vocab"], "embed", data["embed_tensor"], "out", data["output_tensor"])
keep = sorted(set([i for i in range(V) if i % 2 == 0] + list(range(V - 8, V))))
idm = {o: n for n, o in enumerate(keep)}
rep = prune_gguf(src, dst, keep, idm, pad_to=64)
verify_gguf(dst, rep["padded_vocab"])

r2 = GGUFReader(dst)
for t in r2.tensors:
    print("  ", t.name, list(t.shape), int(t.tensor_type), int(t.n_bytes))
    if t.name == "blk.0.attn_k.weight":
        assert bytes(np.frombuffer(t.data[t.data_offset:t.data_offset + t.n_bytes], np.uint8)) == ref[t.name], "passthrough bytes differ"
        print("   passthrough bytes identical")

print("eos", r2.get_field("tokenizer.ggml.eos_token_id").contents(),
      "ple.eos", r2.get_field("qwen4exp.ple.eos_token_id").contents())
print("SYNTHETIC ROUND-TRIP OK")
