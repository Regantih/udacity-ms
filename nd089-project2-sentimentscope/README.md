# SentimentScope: Transformers for Movie Review Sentiment Analysis

Udacity **AI Programming with Python (nd089)** — Project 2.

## Overview
Binary sentiment classification of IMDB movie reviews (50,000 reviews: 25,000 train / 25,000 test) using a custom transformer implemented in PyTorch and trained from scratch (no pretrained weights).

- **Data**: IMDB Large Movie Review Dataset; the 25,000 training reviews are shuffled and split 90/10 into 22,500 training and 2,500 validation reviews. HTML line breaks are removed.
- **Tokenization**: Hugging Face `bert-base-uncased` subword tokenizer, 256-token max length, wrapped in a custom `IMDBDataset` and PyTorch `DataLoader`.
- **Model**: 4-layer, 8-head decoder-style transformer (`d_embed=256`, 256-token context), mean pooling over non-padding token embeddings, and a bias-free linear head with 2 logits (negative / positive). ~11.0M parameters.
- **Training**: AdamW (lr 3e-4, weight decay 0.01) with warm-up + cosine decay, gradient clipping, batch size 32, 6 epochs. Validation accuracy is computed each epoch and only the best checkpoint is kept, as a single file `sentimentscope_model.pt`.

## Results
| Metric | Value |
|---|---|
| Validation accuracy, Epoch 1 | 76.48% |
| Validation accuracy, Epoch 2 | 80.68% |
| Validation accuracy, Epoch 3 | 84.44% |
| **Best validation accuracy (Epoch 4)** | **84.92%** |
| Validation accuracy, Epoch 5 | 84.28% |
| Validation accuracy, Epoch 6 | 84.40% |
| **Test accuracy (25,000 reviews)** | **81.56%** (rubric target: > 75%) |

The Epoch 4 checkpoint was reloaded before evaluation on the test set.

## Files
- `SentimentScope.ipynb` — completed notebook with all code, outputs, plots and conclusions.

The IMDB dataset (`aclImdb`) and the 52.7 MB model checkpoint `sentimentscope_model.pt` are not included; re-running the notebook regenerates the checkpoint.

## Running
Requires Python 3.10 with numpy, pandas, torch, transformers and tokenizers. Place the extracted `aclImdb` dataset outside this folder (or update the data path in the notebook), then run all cells of `SentimentScope.ipynb`.
