# LIDR

LIDR (Yang et al., ICLR 2025) adapted to candidate ranking (Sec. 3.2; App. A, Training details and Table 15). For every
training question whose top-1 answers in English and in language X differ, it uses MAPO's pair in X (the X candidate
of the English answer over X's own answer) and the mirrored English pair (the English answer over the English
candidate of X's answer). DPO as MAPO (learning rate 5e-6, beta 0.1) plus the NLL of the chosen answers (weight 1),
for two iterations: the second starts from, and is regularised towards, the first-iteration model, with pairs from that
model's rankings of the training split. Shared code, settings and environment: `methods/README.md`.

```bash
python methods/predict.py --dataset bmlama --model qwen          # GPU (vLLM), once per dataset and model
python methods/lidr/train.py --setup bilingual --dataset bmlama --model qwen --target fr --iteration 1
python methods/lidr/train.py --setup bilingual --dataset bmlama --model qwen --target fr --iteration 2
python methods/lidr/train.py --setup joint --dataset bmlama --model qwen --iteration 1   # then --iteration 2
```

Iteration 2 first runs `methods/predict.py` with the iteration-1 model (in a subprocess) and then trains; add
`--remove_iteration1` to delete the iteration-1 model afterwards, as `experiments/1_in_domain/train.sh` does.
`--pairs_only` writes the pairs and stops (iteration 1 needs no GPU).

```
data/preference/<dataset>/<model>/lidr_iter1/en-<x>.json            iteration 1 (from the base model; both setups)
data/train_predictions/<dataset>/<model>/lidr_bi_iter1/en-<x>/      rankings of a bilingual iteration-1 model
data/train_predictions/<dataset>/<model>/lidr_joint_iter1/          rankings of the joint iteration-1 model
data/preference/<dataset>/<model>/lidr_{bi,joint}_iter2/en-<x>.json iteration 2
checkpoints/<paper checkpoint name>                                 final model; iteration 1: "LIDR-iter1" in the name
```

The joint model trains on the files of all en-X pairs, concatenated in language order. The paper's Qwen2.5 joint
MMMLU model was trained on 4 GPUs (`torchrun --nproc_per_node 4 methods/lidr/train.py ...`, per-device batch 1, total
batch 4); under torchrun, run iteration 2 once with `--pairs_only` first, so that the rankings are computed in a single
process.
