# Deep Learning Lab - Continuous Evaluation Programs

Programs 1-10 from the Deep Learning (24AM5PCDEL) continuous evaluation list, implemented and
executed end to end. Every notebook here has been run and contains its real outputs, including the
printed metrics and the plots.

**Name:** Mithun Sidhaarth A M
**USN:** 1BF24AI103
**Semester:** V, Section 5B
**Course:** Deep Learning (24AM5PCDEL)

## Programs

| # | Notebook | What it covers |
|---|----------|----------------|
| 1 | `program_01_neuron_activations.ipynb` | Neuron from scratch; Sigmoid/Tanh/ReLU/Leaky ReLU/GELU/SiLU with derivatives; gradient product over a 20-layer chain |
| 2 | `program_02_mlp_backprop.ipynb` | Perceptron and its XOR failure; MLP with backpropagation in NumPy; numerical gradient check; zero/random/Xavier/He initialisation on Fashion-MNIST |
| 3 | `program_03_optimization_regularization.ipynb` | Batch vs mini-batch vs stochastic descent; SGD/momentum/Adam with step-decay; overfitting, dropout, L2, augmentation, early stopping; plain vs residual MLP |
| 4 | `program_04_cnn_cifar10.ipynb` | NumPy convolution and max-pooling checked against PyTorch; kernel/stride/padding table; CNN on CIFAR-10 with confusion matrix and per-class accuracy |
| 5 | `program_05_residual_cnn_gradcam.ipynb` | Plain vs residual CNN, batch norm, augmentation; pretrained ResNet-18 frozen vs partial fine-tuning; feature maps and Grad-CAM |
| 6 | `program_06_text_cnn_agnews.ipynb` | Multi-kernel 1D CNN on AG News vs mean-pooled embedding baseline; spelling-error ablation |
| 7 | `program_07_numpy_rnn_bptt.ipynb` | RNN and BPTT in NumPy; numerical gradient check; hidden-state evolution; spoken digits from MFCC features (FSDD) |
| 8 | `program_08_rnn_lstm_gru.ipynb` | SimpleRNN vs LSTM vs GRU on a memory task; gradient through time; clipping; IMDB sentiment with masking, single vs bidirectional |
| 9 | `program_09_attention_pooling.ipynb` | Mean vs learned vs gated attention pooling over an LSTM on Fashion-MNIST patch sequences, with attention overlays |
| 10 | `program_10_transformer.ipynb` | Scaled dot-product and multi-head attention, positional encoding, encoder block from scratch; Transformer vs LSTM baseline with class-token attention maps |

## Running

```bash
pip install -r requirements.txt
jupyter notebook
```

Each notebook downloads the data it needs on first run (Fashion-MNIST, CIFAR-10, AG News, the Free
Spoken Digit Dataset, IMDB reviews). Training uses small subsets and few epochs so that every notebook
finishes on a CPU in a couple of minutes; the subset sizes and epoch counts are set in the data cell of
each notebook and the observations at the end of each notebook say so.
