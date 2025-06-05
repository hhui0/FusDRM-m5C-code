# FusDRM-m5C：a hybrid model for accurate prediction of 5-Methylcytosine modification sites based on feature fusion and attention mechanism

## Overview


This project introduces **FusDRM-m5C**, a novel deep learning framework specifically designed for highly accurate m5C site prediction directly from RNA sequences. FusDRM-m5C employs a sophisticated multi-branch architecture that processes three distinct types of biological features in parallel, each capturing different aspects of the RNA sequence:
1.  **Sequence Composition**: Encoded using one-hot representation.
2.  **Physicochemical and Geometrical Properties**: Represented by Z-curve features.
3.  **Local Structural Context**: Captured through RNA secondary structure information.

The framework first learns initial representations for these features independently. Subsequently, Dilated Convolutional Neural Networks (DCNNs) are applied to each branch to effectively capture multi-scale contextual patterns and long-range dependencies within the sequences. A key component is the Multi-Head Self-Attention (MHSA) mechanism, which dynamically fuses the information learned from these diverse feature streams. Residual connections are incorporated throughout the network to ensure stable and effective training. Finally, a fully connected network processes the fused features to generate a precise probability score for m5C site identification.

![FusDRM-m5C Model Architecture](FusDRM-m5C.jpg)



## Website

The project website at [https://complete-pretty-hog.ngrok-free.app](https://complete-pretty-hog.ngrok-free.app) provides an interactive interface for making m5C site predictions directly online.


## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/FusDRM-m5C.git
    cd FusDRM-m5C
    ```
2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Configuration

Parameters for training, prediction, model architecture, and data processing are primarily managed through the `config.yaml` file. Please review and modify it according to your needs before running any scripts. Key configurable aspects include:

*   Model hyperparameters
*   Paths to datasets
*   Training settings

## Usage

To use the FusDRM-m5C model programmatically for prediction, you can follow these steps:

1. Import the classifier and the utils from the project folder.

```python
from models.FusDRM_m5C import classifier
from utils.one_trial import LitModel
from utils.prepare_data import get_deepm5C
```

2. Get the m5C data as trainset and testset.

```python
trainset, testset = get_deepm5C()
```

3. Get the hyperparameters and the model parameters of the classifier.

```python
hparams = classifier.get_hparams()
model_params = classifier.get_model_params()
```

4. Create a LitModel instance with the classifier, the hyperparameters, and the model parameters.

```python
model = LitModel(classifier, hparams , model_params)
```

5. Use the `test` function to perform prediction and evaluation on the testset. You need to specify the checkpoint path of the trained model.

```python
model.test(testset, ckpt_path="ckpt/mcc=0.867.ckpt")
```

6. Use the `predict_proba` function to get the probability of each sample containing an m5C site. You need to specify the checkpoint path of the trained model.

```python
proba = model.predict_proba(testset, ckpt_path="ckpt/mcc=0.867.ckpt")
```
