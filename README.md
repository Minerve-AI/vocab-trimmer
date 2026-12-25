# Vocabulary Trimmer

Language-based vocabulary reduction for LLMs (dense & MoE). Supports both
Safetensors (HF Transformers) and GGUF backends.

## Installation

Each OS has a matching script: **install**, **uninstall**, **run GUI**.

| Action | Windows (double-click) | Linux |
|--------|------------------------|-------|
| Install | `install_deps.cmd` | `./install_deps.sh` |
| Uninstall | `uninstall_deps.cmd` | `./uninstall_deps.sh` |
| Run GUI | `run_gui.cmd` | `./run_gui.sh` |

### Windows
Double-click `install_deps.cmd` — installs CUDA PyTorch + dependencies.
`uninstall_deps.cmd` removes them; `run_gui.cmd` opens the GUI.

### Linux
```bash
chmod +x install_deps.sh run_gui.sh uninstall_deps.sh   # first time only
./install_deps.sh                                        # CUDA PyTorch + deps + venv
./run_gui.sh                                             # launch the GUI
./uninstall_deps.sh                                      # remove deps
```

The Linux script creates a `.venv` (required — system pip is PEP 668
locked) and warns if Tkinter is missing (`sudo apt install python3-tk`).
CPU-only: edit `install_deps.sh` to drop `--index-url`.

> `--device auto` uses the GPU when available, so the same commands run on both OS.

## Usage

### GUI
```bash
python vocab_runner.py --gui
```

### CLI (headless)
```bash
# Default trimming (keeps Latin + Greek)
python vocab_runner.py --model Qwen/Qwen3-0.6B --output ./output

# Custom scripts
python vocab_runner.py \
    --model /path/to/my/model \
    --output ./output \
    --keep Latin Greek \
    --remove Cyrillic CJK Arabic Devanagari \
    --device auto \
    --dtype bf16 \
    --4bit \
    --pad-to 64
```

### GGUF trimming
Point `--model` at a `.gguf` file and add `--format gguf` (single file or one
part of a split set). The tokenizer metadata is re-trimmed and the embedding /
LM-head rows are row-gathered. For split GGUF sets (model part + n-gram/engram
part), run the trimmer on each part separately; the n-gram table is passed
through untouched.
```bash
python vocab_runner.py --model model-part1.gguf --format gguf --output out/model-part1.gguf
python vocab_runner.py --model engram-part2.gguf --format gguf --output out/engram-part2.gguf
```

### Available scripts
- `Latin` — EN, FR, DE, ES, IT, PT, NL, PL, RO, HU…
- `Greek` — Greek
- `Cyrillic` — RU, UK, BG, SR, MK…
- `CJK` — Chinese, Japanese, Korean
- `Arabic` — Arabic
- `Devanagari` — Hindi, Nepali, Marathi
- `Bengali`, `Gurmukhi`, `Gujarati`, `Tamil`, `Telugu`, `Kannada`, `Malayalam`
- `Thai`, `Lao`, `Myanmar`, `Khmer`
- `Georgian`, `Armenian`, `Ethiopic`, `Tibetan`, `Sinhala`, `Mongolian`

## Output

```
output/
├── model/                    # Trimmed model (safetensors)
│   ├── model-00001-of-00002.safetensors
│   ├── model-00002-of-00002.safetensors
│   ├── model.safetensors.index.json
│   ├── config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
├── id_mapping.json           # old_id → new_id mapping
└── report.json               # Full report
```

## Supported architectures

| Type | Support | Notes |
|------|---------|-------|
| Dense (Llama, Mistral…) | ✓ | Embed + LM-head resized |
| MoE (Qwen3, Qwen4, Mixtral…) | ✓ | Experts untouched, only embed + lm_head resized |
| Tied weights | ✓ | Untied automatically after resize |
| GGUF (incl. split model + engram) | ✓ | Tokenizer metadata re-trimmed, embeddings row-gathered; n-gram table passed through |

### Padding to a multiple of 64

The `--pad-to 64` option aligns the vocabulary to the nearest multiple of 64 to
optimize NVIDIA Tensor Cores (RTX 3090+):

```bash
# 60234 → 60256 (+22 dummy tokens, never reached)
python vocab_runner.py --model Qwen/Qwen3-0.6B --output ./output --pad-to 64
```

| Value | Usage |
|-------|-------|
| `0` (default) | No padding |
| `8` | NVIDIA FP16/BF16 minimum |
| `64` | Optimal for all recent NVIDIA architectures |

## Typical gains

| Model | Vocab → | Size reduction | Decode gain |
|-------|---------|----------------|-------------|
| Qwen3-0.6B (151K) | ~60K | ~25% | ~50% |
| Gemma-3-1B (256K) | ~100K | ~30% | ~60% |
| Llama-3.2-1B (128K) | ~90K | ~15% | ~44% |

> For MoE models, the size gain is smaller (vocab = 10–20% of the total) but the
> **generation-speed** gain stays significant because the LM-head runs on every token.

## Notes

- Special tokens (BOS, EOS, PAD, UNK) are **always kept**
- Audio/TTS/visual special tokens (e.g. `<|audio_start|>`, `<tts_pad>`) are **always kept**
- Tokens with unknown scripts are **kept for safety**
- Logs are automatically written to `logs/<timestamp>_trim.log`
- `--device auto` uses the GPU when available
