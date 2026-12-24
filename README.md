# Custom Speech-to-Text (CTC) from Scratch in PyTorch

**Candidate:** Karthik Sai Kolipaka  
**Company:** Web3Task — AI/ML Engineering Intern Take-Home Assignment

## Assignment Objective
Build a custom Speech-to-Text (STT) pipeline from scratch using PyTorch (random weight initialization, no pretrained models or external ASR frameworks) and demonstrate architectural correctness by overfitting 10 real audio samples from LibriSpeech `dev-clean`.

## Technology Stack
- **Deep Learning:** PyTorch (`torch`, `torchaudio`)
- **Audio & Numerics:** `soundfile`, `numpy`, `pandas`
- **Visualization & Notebook:** `matplotlib`, Jupyter / Google Colab
- **Testing:** `pytest`

## Architecture Overview
`SpeechToTextModel` (602,653 parameters):
1. **Input:** Normalized log Mel-spectrograms `[batch, time, 80]`
2. **Conv1D Block 1:** `Conv1d(80 -> 128, kernel_size=5, stride=2, padding=2)` + `ReLU` (~2x temporal downsampling)
3. **Conv1D Block 2:** `Conv1d(128 -> 128, kernel_size=3, stride=1, padding=1)` + `ReLU`
4. **Sequence Modeling:** Packed 2-layer Bidirectional GRU (`hidden_size=128`, output `256`)
5. **Classification Head:** `Linear(256 -> 29)` producing logits `[time_out, batch, 29]`
6. **Loss & Decoding:** `nn.CTCLoss(blank=0)` + manual greedy CTC decoder

## Dataset Source
- **Source:** 10 real short English speech clips from **LibriSpeech `dev-clean`** (`openslr/librispeech_asr` validation split via Hugging Face Datasets Server API), cached locally under `data/audio/` with metadata in `data/metadata.json`.
- **Preprocessing:** Mono conversion, 16,000 Hz resampling, 80-bin log Mel-spectrograms (`n_fft=400`, `win_length=400`, `hop_length=160`), and per-utterance mean-variance normalization.

## Installation Instructions
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Notebook Execution Instructions (Recommended — Google Colab)
1. Upload `speech_to_text.ipynb` to Google Colab.
2. Select a GPU runtime (e.g., **T4 GPU**).
3. Click **Runtime -> Run all**. The notebook is 100% self-contained: it installs missing dependencies, downloads the 10 LibriSpeech samples, runs inline unit assertions, trains the model, evaluates all 10 samples, and saves outputs under `outputs/`.

## Training & Evaluation Instructions (Modular Python Scripts)
```bash
# Run unit tests
pytest -v

# Train from scratch on 10 cached/downloaded LibriSpeech samples
python train.py --max-epochs 400 --lr 0.003

# Evaluate saved checkpoint
python evaluate.py --checkpoint outputs/best_model.pt
```

## Actual Results (Colab Tesla T4 Run)
Executed on `cuda` (`Tesla T4`, `PyTorch 2.14.1+cu130`, `torchaudio 2.11.0+cu130`):
- **Total Epochs:** 400 (Elapsed: `18.96s`)
- **Initial CTC Loss (Epoch 1):** `10.033973`
- **Final CTC Loss (Evaluation):** `0.011880`
- **Character Error Rate (CER):** `0.0000` (0%)
- **Word Error Rate (WER):** `0.0000` (0%)
- **Exact Transcription Matches:** `10 / 10`

## Project Structure
```text
Web3Task_STT_Assignment/
├── speech_to_text.ipynb   # Self-contained executed Colab notebook
├── train.py               # Full-batch CTC training script
├── model.py               # SpeechToTextModel (Conv1D + Packed BiGRU)
├── dataset.py             # LibriSpeech downloader, Mel extraction, collate_fn
├── tokenizer.py           # 29-token CharTokenizer (blank=0, a-z, space, ')
├── decoder.py             # Manual greedy CTC decoder
├── evaluate.py            # CER, WER, and exact-match evaluation script
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── DESIGN.md              # One-page architecture & design document
├── .gitignore
├── tests/
│   └── test_stt.py        # Unit & integration tests
└── outputs/
    ├── training_log.txt   # Actual Colab training & evaluation log
    ├── predictions.txt    # All 10 ground-truth vs predicted transcriptions
    └── loss_curve.png     # Actual CTC loss curve from Colab run
```

## Limitations
- **Overfit Test Only:** The model was trained and evaluated on the same 10 utterances to verify CTC alignment, padding/packing, and gradient flow. It does not generalize to unseen speakers or utterances.
- **Colab Runtime Artifacts:** `best_model.pt` and `training_history.csv` were generated inside the Colab runtime during execution; `speech_to_text.ipynb` (with full cell outputs), `training_log.txt`, `predictions.txt`, and `loss_curve.png` are included in this package.
