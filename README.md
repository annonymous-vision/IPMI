# IPMI annonymous
Checkpoints and OOD dataset will be available post decision.
## Unizip the code first

Create a Python 3.10 environment with a CUDA-enabled GPU:

```bash
conda create -n mammocarl-inference python=3.10 -y
conda activate mammocarl-inference
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.57.6 peft==0.14.0 accelerate==1.10.1 safetensors==0.8.0 numpy==1.26.3 pillow==11.1.0 efficientnet-pytorch==0.7.1
```

# Run

Supply four preprocessed mammogram images bound to the named views. Images are converted to RGB and resized to 912 ×
1520 pixels before feature extraction.

```bash
bash run.sh \
  --base-model /path/to/qwen3-vl-8b-instruct \
  --alignment-checkpoint /path/to/alignment-checkpoint \
  --sft-checkpoint /path/to/sft-snapshot \
  --encoder-checkpoint /path/to/encoder-checkpoint \
  --calibration /path/to/matched-calibration.json \
  --lmlo /path/to/left-mlo.png \
  --lcc /path/to/left-cc.png \
  --rmlo /path/to/right-mlo.png \
  --rcc /path/to/right-cc.png \
  --output /path/to/report.json
```

