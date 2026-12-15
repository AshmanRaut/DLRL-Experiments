# Deep Learning & Reinforcement Learning (DLRL) Lab Experiments

A structured collection of **13 hands-on Jupyter notebooks** from the **Deep Learning & Reinforcement Learning (DLRL)** course lab (Fr. CRCE), progressing step by step from single-layer NumPy perceptrons to backpropagation MLPs, convolutional vision networks (Keras & PyTorch), recurrent sequence models (RNN & LSTM), denoising autoencoders, conditional GANs (Pix2Pix), and pretrained Transformer summarization models (BART).

> **Note on Scope:** This repository contains the Deep Learning lab series (Modules 1–6 below), including both core lab notebooks and an optimized cross-framework PyTorch implementation in [`notebooks/extras/`](notebooks/extras/).

---

## Learning Progression

```mermaid
flowchart LR
    M1["1. Perceptrons<br/>(AND, NOR, Bipolar)"] --> M2["2. MLPs & Backprop<br/>(XOR, Boston, MNIST)"]
    M2 --> M3["3. CNNs<br/>(MNIST Keras/PyTorch, CIFAR-10)"]
    M3 --> M4["4. Sequence Models<br/>(SimpleRNN vs LSTM)"]
    M4 --> M5["5. Generative & Unsupervised<br/>(Autoencoder, Pix2Pix GAN)"]
    M5 --> M6["6. Transformers<br/>(BART Summarization + ROUGE)"]
```

### Quick-Reference Index (Recommended Study Order)

| # | Module | Notebook | Task / Focus | Framework | Key Result |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | Perceptrons | [AND_perceptron.ipynb](notebooks/AND_perceptron.ipynb) | Binary `AND` logic gate | NumPy | Converges in Epoch 0 (`w=[0.2, 0.1], b=-0.2`) |
| 2 | Perceptrons | [NOR_perceptron.ipynb](notebooks/NOR_perceptron.ipynb) | Binary `NOR` logic gate | NumPy | Converges in Epoch 2 (`w=[-1, -1], b=0`) |
| 3 | Perceptrons | [Exp1Postlab.ipynb](notebooks/Exp1Postlab.ipynb) | Bipolar `±1` 4-feature classifier | NumPy | Converges in Epoch 0 (`w=[-0.2, 0.3, 0.5, 0.3]`) |
| 4 | MLPs & Backprop | [XOR_Backpropgation_MLP.ipynb](notebooks/XOR_Backpropgation_MLP.ipynb) | Non-linear `XOR` via manual backprop | NumPy | MSE `7.43e-5` (epoch 9000); 4/4 exact |
| 5 | MLPs & Backprop | [Boston.ipynb](notebooks/Boston.ipynb) | Boston Housing price regression | TensorFlow / Keras | Test MAE `2.4271`, RMSE `3.3218` |
| 6 | MLPs & Backprop | [MNIST_MLP.ipynb](notebooks/MNIST_MLP.ipynb) | Digit classification (`28×28` flattened) | TensorFlow / Keras | Test Accuracy `97.90%` |
| 7 | CNNs | [MNIST_CNN.ipynb](notebooks/MNIST_CNN.ipynb) | Digit classification (`Conv2D` + `MaxPool`) | TensorFlow / Keras | Test Accuracy `99.17%` |
| 8 | CNNs (Extra) | [MNIST_CNN_PyTorch_Optimized.ipynb](notebooks/extras/MNIST_CNN_PyTorch_Optimized.ipynb) | Accelerated PyTorch port (`CUDA`/`MPS`/`CPU`) | PyTorch | Test Accuracy `98.94%` (`~1.4s/epoch` on MPS) |
| 9 | CNNs | [CIFAR-10_CNN.ipynb](notebooks/CIFAR-10_CNN.ipynb) | 10-class RGB classification + augmentation | TensorFlow / Keras | Test Accuracy `81.15%` |
| 10 | Sequence Models | [RNN_LSTM.ipynb](notebooks/RNN_LSTM.ipynb) | `AirPassengers` monthly forecasting | TensorFlow / Keras | LSTM RMSE `41.03` vs SimpleRNN `42.66` |
| 11 | Representation & GenAI | [MNIST_Autoencoder.ipynb](notebooks/MNIST_Autoencoder.ipynb) | Denoising Autoencoder reconstruction | Keras | Val MSE `0.0135` (2 epochs) |
| 12 | Representation & GenAI | [GAN_CPU_Optimized.ipynb](notebooks/GAN_CPU_Optimized.ipynb) | Paired grayscale-to-RGB Pix2Pix GAN | TensorFlow / Keras | 100 CPU epochs (`~18.3s/epoch`) |
| 13 | Transformers | [Transformer_BART.ipynb](notebooks/Transformer_BART.ipynb) | Abstractive summarization + ROUGE | Hugging Face `transformers` | Mean `ROUGE-1: 0.2646`, `ROUGE-L: 0.2270` |

---

## Detailed Notebook Guide

### Module 1: Single-Layer Perceptrons (NumPy from Scratch)

Start here to understand linear decision boundaries, threshold activations, and iterative weight updates before introducing hidden layers or frameworks.

1. **[`notebooks/AND_perceptron.ipynb`](notebooks/AND_perceptron.ipynb)**
   - **Goal:** Learn the binary `AND` truth table (`[0, 0, 0, 1]`) using a Rosenblatt perceptron.
   - **Implementation:** Zero-initialized weights (`[0.0, 0.0]`), `bias = 0`, `learning_rate = 0.1`, step activation (`1 if net >= 0 else 0`), trained for `10` epochs.
   - **Outcome:** Converges on the first epoch (`weights = [0.2, 0.1]`, `bias ≈ -0.2`) with zero error across all 4 patterns.

2. **[`notebooks/NOR_perceptron.ipynb`](notebooks/NOR_perceptron.ipynb)**
   - **Goal:** Learn the binary `NOR` truth table (`[1, 0, 0, 0]`), reinforcing negative weight updates.
   - **Implementation:** Zero-initialized weights, `bias = 0`, `learning_rate = 1`, `epochs = 3`.
   - **Outcome:** Converges by Epoch 2 (`weights = [-1.0, -1.0]`, `bias = 0`) and classifies all 4 inputs accurately.

3. **[`notebooks/Exp1Postlab.ipynb`](notebooks/Exp1Postlab.ipynb)**
   - **Goal:** Apply the perceptron learning rule to multi-feature continuous vectors with **bipolar** targets (`-1` / `+1`).
   - **Implementation:** Three 4-dimensional samples (`[[1, -2, 0, -1], [0, 1.5, -0.5, -1], [-1, 1, 0.5, -1]]`) with targets `[-1, -1, 1]`, initial weights `[1.0, -1.0, 0.0, 0.5]`, `learning_rate = 0.1`, bipolar threshold (`1 if net >= 0 else -1`), `10` epochs (`net = np.dot(X[i], weights)` while `bias` is updated separately to `0.2`).
   - **Outcome:** Converges in Epoch 0 to `weights = [-0.2, 0.3, 0.5, 0.3]` and correctly separates all samples.

---

### Module 2: Multi-Layer Perceptrons & Backpropagation

Once linear separability limits are clear, this module introduces hidden layers, non-linear activation functions, chain-rule backpropagation, and deep MLPs for regression and image classification.

4. **[`notebooks/XOR_Backpropgation_MLP.ipynb`](notebooks/XOR_Backpropgation_MLP.ipynb)**
   - **Goal:** Solve the linearly inseparable `XOR` gate (`[0, 1, 1, 0]`) from scratch using manual backpropagation.
   - **Architecture & Training:** `2 -> 2 -> 1` MLP (`W1 (2×2)`, `W2 (2×1)`) using `sigmoid` activations (the notebook also implements `tanh`, `relu`, `leaky_relu`, and their derivatives), half-MSE loss, `learning_rate = 0.1`, and `10,000` epochs.
   - **Outcome:** Loss decreases from `0.1256` (epoch 0) to `7.43e-5` (epoch 9000); outputs `[0.0115, 0.9868, 0.9892, 0.0103]` threshold cleanly to `[0, 1, 1, 0]`.

5. **[`notebooks/Boston.ipynb`](notebooks/Boston.ipynb)**
   - **Goal:** Predict continuous house prices on the **Boston Housing** dataset (`404` training / `102` test samples, `13` features).
   - **Pipeline & Architecture:** `StandardScaler` feature normalization followed by `Sequential([Dense(64, 'relu'), Dense(32, 'relu'), Dense(16, 'relu'), Dense(1, 'linear')])` (`3,521` trainable parameters).
   - **Training & Metrics:** `Adam(learning_rate=0.001)`, `mse` loss, `500` epochs, `batch_size = 16`, `validation_split = 0.2`. Achieves **Test MAE: `2.4271`**, **Test MSE: `11.0345`**, **Test RMSE: `3.3218`**, with loss curves, prediction comparison table, and an actual-vs-predicted scatter plot.

6. **[`notebooks/MNIST_MLP.ipynb`](notebooks/MNIST_MLP.ipynb)**
   - **Goal:** Transition to 10-class image classification on **MNIST** (`60,000` train / `10,000` test, `28×28` grayscale pixels normalized to `[0, 1]`).
   - **Architecture & Training:** `Flatten(28, 28) -> Dense(128, relu) -> Dense(64, relu) -> Dense(32, relu) -> Dense(10, softmax)` trained with `Adam(0.001)`, `sparse_categorical_crossentropy`, `10` epochs, `batch_size = 32`, `validation_split = 0.1`.
   - **Outcome:** Achieves **Test Accuracy: `97.90%` (`0.9790`)** and **Test Loss: `0.0886`**, serving as the baseline for CNN models in Module 3.

---

### Module 3: Convolutional Neural Networks (Computer Vision)

These notebooks replace flat pixel vectors with spatial convolutions, pooling, regularization, data augmentation, and cross-framework GPU/MPS acceleration.

7. **[`notebooks/MNIST_CNN.ipynb`](notebooks/MNIST_CNN.ipynb)**
   - **Goal:** Improve spatial representation on **MNIST** (`(28, 28, 1)` inputs, one-hot labels) using a 2D CNN in Keras.
   - **Architecture & Training:** `Conv2D(32, 3×3) -> MaxPooling2D(2×2) -> Conv2D(64, 3×3) -> MaxPooling2D(2×2) -> Conv2D(64, 3×3) -> Flatten -> Dense(64, relu) -> Dropout(0.5) -> Dense(10, softmax)` (`93,322` parameters). Trained for `10` epochs (`batch_size = 128`, `Adam`, `categorical_crossentropy`).
   - **Outcome:** Improves accuracy over the MLP baseline to **Test Accuracy: `99.17%` (`0.9917`)** and **Test Loss: `0.0299`**, accompanied by a confusion matrix heatmap and misclassified digit inspection.

8. **[`notebooks/extras/MNIST_CNN_PyTorch_Optimized.ipynb`](notebooks/extras/MNIST_CNN_PyTorch_Optimized.ipynb)**
   - **Goal:** Cross-framework **PyTorch** port of the MNIST CNN with accelerator-aware optimizations (`CUDA -> Apple MPS -> CPU`).
   - **Architecture & Optimizations:** Equivalent `CNN(nn.Module)` (`576 -> 64 -> 10` linear head), `CrossEntropyLoss`, `Adam`, `90/10` train/val split (`54,000` / `6,000` / `10,000`), accelerator-resident dataset tensors (`batch_size = 512` on Apple MPS, `1024` CUDA, `256` CPU), `zero_grad(set_to_none=True)`, and synchronized epoch timing (`~1.4s/epoch` on Apple MPS).
   - **Outcome:** Achieves **Test Accuracy: `98.94%` (`0.9894`)** and **Test Loss: `0.0312`**, with accuracy/loss curves, confusion matrix, and error visualization.

9. **[`notebooks/CIFAR-10_CNN.ipynb`](notebooks/CIFAR-10_CNN.ipynb)**
   - **Goal:** Scale CNNs to 3-channel RGB natural images (**CIFAR-10**: `45,000` train / `5,000` val / `10,000` test, `32×32×3`, 10 classes).
   - **Architecture & Training:** Keras Functional API with on-the-fly `data_augmentation` (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`), three `conv_block` stages (`32`, `64`, `128` filters; two `Conv2D(3×3, same) -> BatchNormalization -> ReLU` layers + `MaxPooling2D(2)` per stage), progressive `Dropout(0.2, 0.3, 0.4)`, and `GlobalAveragePooling2D -> Dense(128, relu) -> Dropout(0.5) -> Dense(10, softmax)` (`306,154` parameters). Trained with `Adam(1e-3)`, `EarlyStopping(patience=10)`, and `ReduceLROnPlateau(factor=0.5, patience=4)` over `50` epochs (`batch_size = 64`).
   - **Outcome:** Reaches **Test Accuracy: `81.15%` (`0.8115`)** and **Test Loss: `0.5685`**, outputs a full per-class classification report & confusion matrix, and saves the trained model to [`notebooks/cifar10_cnn.keras`](notebooks/cifar10_cnn.keras).

---

### Module 4: Recurrent Architectures & Time-Series Forecasting

10. **[`notebooks/RNN_LSTM.ipynb`](notebooks/RNN_LSTM.ipynb)**
    - **Goal:** Compare a vanilla **SimpleRNN** against an **LSTM** on univariate time-series forecasting using [`notebooks/datasets/AirPassengers.csv`](notebooks/datasets/AirPassengers.csv) (`144` monthly observations from `1949-01` to `1960-12`).
    - **Pipeline & Models:** `MinMaxScaler(0, 1)`, 12-month sliding window (`(132, 12, 1)`), chronological `80/20` split (`105` train / `27` test). Evaluates `SimpleRNN(50) -> Dense(1)` (`2,651` params) vs. `LSTM(50) -> Dense(1)` (`10,451` params), both trained for `100` epochs (`batch_size = 16`, `adam`, `mse`).
    - **Outcome:** On inverse-scaled passenger forecasts, **LSTM achieves RMSE `41.03` (`41.0304`)** vs. **SimpleRNN RMSE `42.66` (`42.6649`)**, illustrating better sequence modeling over longer seasonal windows.

---

### Module 5: Representation Learning & Generative Models

11. **[`notebooks/MNIST_Autoencoder.ipynb`](notebooks/MNIST_Autoencoder.ipynb)**
    - **Goal:** Reconstruct clean handwritten digits from noise-corrupted inputs using a **Denoising Autoencoder**.
    - **Architecture & Training:** Flattened `784`-pixel MNIST inputs corrupted with Gaussian noise (`noise_factor = 0.2`, clipped to `[0, 1]`). Symmetric dense encoder-decoder (`784 -> 500 -> 300 -> 100 -> 300 -> 500 -> 784`, `relu` hidden layers, `sigmoid` output) trained to map `x_train_noisy -> x_train` with `mean_squared_error` and `adam` (`2` epochs, `batch_size = 200`).
    - **Outcome:** Achieves **Train MSE: `0.0164`** and **Validation MSE: `0.0135`**, visually reconstructing digits from noisy test images.

12. **[`notebooks/GAN_CPU_Optimized.ipynb`](notebooks/GAN_CPU_Optimized.ipynb)**
    - **Goal:** Paired image-to-image translation (grayscale-to-RGB landscape colorization) using a **Pix2Pix-style Conditional GAN**, tuned for CPU training.
    - **Data & Architecture:** Loads `2,200` paired `128×128` grayscale and color images (`2,000` train pairs, `BATCH_SIZE = 8`, `250` batches/epoch).
      - **Generator (`10,466,435` params):** U-Net with 7 downsampling blocks (`32->64->128->256×4`) and 6 skip-connected upsampling blocks (`Dropout(0.5)` on the first two decoder blocks) with `sigmoid` RGB output.
      - **Discriminator (`697,089` params):** Conditional PatchGAN taking concatenated `(grayscale, target_or_generated)` pairs.
    - **Training & Inference:** Custom `@tf.function` `GradientTape` loop combining adversarial `BinaryCrossentropy(from_logits=True)` and L1 reconstruction loss (`LAMBDA = 100`) with `Adam(2e-4, beta_1=0.5)` for `100` epochs (`~18.3s/epoch` on CPU; Epoch 100 `Generator loss: 10.7253`, `Discriminator loss: 0.1835`). Includes loss curves and external colorization inference on [`notebooks/datasets/Mac.jpeg`](notebooks/datasets/Mac.jpeg).

---

### Module 6: Transformers & Pretrained NLP

13. **[`notebooks/Transformer_BART.ipynb`](notebooks/Transformer_BART.ipynb)**
    - **Goal:** Perform abstractive text summarization using a pretrained encoder-decoder Transformer and quantify quality using **ROUGE** metrics.
    - **Pipeline & Evaluation:** Uses Hugging Face `transformers` `pipeline("summarization", model="facebook/bart-large-cnn")` (accelerated on Apple `mps:0`) and the `evaluate` library's `rouge` metric across single-sentence and multi-passage benchmarks (covering Transformers, climate change, and public transit).
    - **Outcome:** Reports per-example and mean ROUGE scores across the 3 benchmark passages (**Mean `ROUGE-1: 0.2646`**, **`ROUGE-2: 0.1456`**, **`ROUGE-L: 0.2270`**, **`ROUGE-Lsum: 0.2270`**).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── AND_perceptron.ipynb
    ├── NOR_perceptron.ipynb
    ├── Exp1Postlab.ipynb
    ├── XOR_Backpropgation_MLP.ipynb
    ├── Boston.ipynb
    ├── MNIST_MLP.ipynb
    ├── MNIST_CNN.ipynb
    ├── CIFAR-10_CNN.ipynb
    ├── cifar10_cnn.keras              # Saved Keras model from CIFAR-10_CNN.ipynb
    ├── RNN_LSTM.ipynb
    ├── MNIST_Autoencoder.ipynb
    ├── GAN_CPU_Optimized.ipynb
    ├── Transformer_BART.ipynb
    ├── datasets/
    │   ├── AirPassengers.csv          # Used by RNN_LSTM.ipynb
    │   ├── Mac.jpeg                   # External test image for GAN_CPU_Optimized.ipynb
    │   └── landscape Images/          # (Gitignored — 222 MB paired color/gray dataset)
    └── extras/
        └── MNIST_CNN_PyTorch_Optimized.ipynb
```

---

## Setup & Usage Notes

### Environment & Core Dependencies

The notebooks were developed with **Python 3.10.21**. You can recreate the exact environment from [`requirements.txt`](requirements.txt) (or install only the core libraries below):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** `requirements.txt` was exported on macOS and includes `appnope==0.1.4`. If installing on Linux or Windows, remove that line before running `pip install -r requirements.txt`.

Core libraries only:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python tqdm h5py \
            tensorflow keras torch torchvision transformers evaluate rouge_score jupyter
```

### Dataset Path Notes

- **Built-in Datasets:** `Boston.ipynb`, `MNIST_MLP.ipynb`, `MNIST_CNN.ipynb`, `MNIST_Autoencoder.ipynb`, `CIFAR-10_CNN.ipynb`, and `extras/MNIST_CNN_PyTorch_Optimized.ipynb` automatically download their datasets (`boston_housing`, `mnist`, `cifar10`) via Keras or `torchvision`.
- **Relative Paths:** `RNN_LSTM.ipynb` (`datasets/AirPassengers.csv`), `GAN_CPU_Optimized.ipynb` (`datasets/landscape Images`, `datasets/Mac.jpeg`), `CIFAR-10_CNN.ipynb` (`cifar10_cnn.keras`), and `extras/MNIST_CNN_PyTorch_Optimized.ipynb` (`./data`) use paths relative to each notebook's directory (standard Jupyter working directory).
- **Landscape Colorization Dataset:** Because `notebooks/datasets/landscape Images/` contains 14,259 files (~222 MB), it is excluded via `.gitignore`. Place paired `color/` and `gray/` subdirectories inside `notebooks/datasets/landscape Images/` before re-running `GAN_CPU_Optimized.ipynb`.
