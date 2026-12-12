# Brain tumour MRI classification: training from scratch vs transfer learning

A PyTorch comparison of four ways to classify brain MRI slices into four classes (glioma, meningioma, pituitary tumour, no tumour): a multilayer perceptron (MLP), a small convolutional neural network (CNN) trained from scratch, a frozen pretrained network with a new classification head, and a partially fine-tuned pretrained network.

Developed as a project for the Machine Learning course at Université de Fribourg. This is an educational analysis, not a diagnostic tool.

## Results (held-out test set, 1,600 images)

| Model | Test accuracy | Macro F1 | Glioma recall | Meningioma recall |
|---|---|---|---|---|
| MLP | 76.25% | 0.75 | 0.62 | 0.54 |
| CNN (from scratch) | 90.19% | 0.90 | 0.76 | 0.88 |
| MobileNetV3-Large, frozen backbone | 86.94% | 0.87 | 0.64 | 0.88 |
| ResNet18, `layer3`, `layer4` and `fc` fine-tuned | 92.81% | 0.93 | 0.78 | 0.96 |

Single run, seed 42. See [METHODS_AND_RESULTS.md](METHODS_AND_RESULTS.md) for methods and per-class metrics.

![Test confusion matrices](figures/confusion_matrices_test.png)

## Repository contents

- `METHODS_AND_RESULTS.md`: data, models, training, results and discussion.
- `notebook/brain_tumour_mri_classification.ipynb`: the full analysis with outputs.
- `figures/`: figures used in the write-up.
- `requirements.txt`: Python dependencies.

## Running the notebook

1. Create an environment (developed with Python 3.10) and install the dependencies: `pip install -r requirements.txt`.
2. Place the data in `data/{train,val,test}/{glioma,meningioma,notumor,pituitary}/`. The images are not included in this repository (see Data below).
3. Open the notebook and run the cells in order.

## Data

The dataset contains 7,200 MRI images from three anatomical views, split into 4,480 training, 1,120 validation and 1,600 test images, with equal numbers per class. The data were provided by the course instructor and are not redistributed here.
