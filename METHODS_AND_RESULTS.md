# Brain tumour MRI classification: training from scratch vs transfer learning

Tyler Wilson

## Summary

I compared four PyTorch models on a four-class brain MRI task (glioma, meningioma, no tumour, pituitary tumour): an MLP, a CNN trained from scratch, a frozen pretrained MobileNetV3-Large with a new head, and a partially fine-tuned ResNet18. The fine-tuned ResNet18 gave the best test accuracy (92.81%), followed by the CNN (90.19%), the frozen MobileNetV3-Large (86.94%) and the MLP (76.25%). In every model glioma was the hardest class to recognise, with recall between 0.62 and 0.78.

## Data

- 7,200 MRI images from three anatomical views, four balanced classes.
- Split: 4,480 training (1,120 per class), 1,120 validation (280 per class) and 1,600 test (400 per class) images.
- All images were resized to 96 x 96 pixels, converted to float32 tensors and normalised with mean 0.5 and standard deviation 0.5 per channel.

![Training samples](figures/dataset_samples_train.png)

## Data augmentation

The augmentations were chosen after looking at the images:

- Random erasing of an 8 x 8 patch (probability 0.5) to mimic dead pixels or file corruption.
- Gaussian blur (kernel size 3) to mimic the noise and blur found in real scans.
- Random horizontal and vertical flips (probability 0.5).

I judged random affine transforms inappropriate, because every scan comes from one of three fixed positions, so rotated scans should not occur.

![Augmented samples](figures/augmented_samples.png)

## Models

| Model | Description |
|---|---|
| MLP | Flatten, then fully connected layers of 512, 256, 256 and 512 units with ReLU, and a 4-way output. |
| CNN | Five convolutional layers (32, 64, 128, 256, 256 channels) with ReLU and two max-pooling layers, then a linear classifier. |
| Frozen pretrained | MobileNetV3-Large with ImageNet weights. All pretrained layers frozen and a new 4-class output layer trained. |
| Fine-tuned | ResNet18 with ImageNet weights. `layer3`, `layer4` and the final `fc` layer trainable, earlier layers frozen. |

## Training

- Adam optimiser, learning rate 0.001, cross-entropy loss, batch size 32, up to 20 epochs, random seed 42.
- Learning rate halved when validation loss did not improve for 4 epochs.
- Early stopping on validation loss (patience 10, minimum improvement 0.001), with the best weights restored.

![Validation loss](figures/validation_loss_all_models.png)

![Validation accuracy](figures/validation_accuracy_all_models.png)

## Test results

| Model | Accuracy | Macro F1 |
|---|---|---|
| MLP | 76.25% | 0.75 |
| CNN (from scratch) | 90.19% | 0.90 |
| MobileNetV3-Large, frozen | 86.94% | 0.87 |
| ResNet18, partly fine-tuned | 92.81% | 0.93 |

Per-class precision, recall and F1 on the 400 test images per class:

| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| MLP | glioma | 0.66 | 0.62 | 0.64 |
| MLP | meningioma | 0.71 | 0.54 | 0.61 |
| MLP | no tumour | 0.81 | 0.96 | 0.88 |
| MLP | pituitary | 0.84 | 0.93 | 0.88 |
| CNN | glioma | 0.92 | 0.76 | 0.83 |
| CNN | meningioma | 0.87 | 0.88 | 0.87 |
| CNN | no tumour | 0.90 | 0.99 | 0.94 |
| CNN | pituitary | 0.92 | 0.98 | 0.95 |
| MobileNetV3 (frozen) | glioma | 0.90 | 0.64 | 0.75 |
| MobileNetV3 (frozen) | meningioma | 0.76 | 0.88 | 0.82 |
| MobileNetV3 (frozen) | no tumour | 0.89 | 0.99 | 0.94 |
| MobileNetV3 (frozen) | pituitary | 0.96 | 0.96 | 0.96 |
| ResNet18 (fine-tuned) | glioma | 0.98 | 0.78 | 0.87 |
| ResNet18 (fine-tuned) | meningioma | 0.87 | 0.96 | 0.91 |
| ResNet18 (fine-tuned) | no tumour | 0.91 | 1.00 | 0.95 |
| ResNet18 (fine-tuned) | pituitary | 0.98 | 0.97 | 0.97 |

![Test confusion matrices](figures/confusion_matrices_test.png)

## Discussion

- **Ranking:** I predicted fine-tuned > frozen > CNN > MLP. The observed order was fine-tuned > CNN > frozen > MLP, so the two middle models were swapped. A likely reason is that the CNN learned features specific to these images from the start, while the frozen backbone could only adapt its final layer.
- **Why the CNN beat the MLP:** The MLP flattens each image, so it loses the spatial neighbourhood structure that convolutional layers keep.
- **Convergence:** In the training curves the fine-tuned model converged fastest, at around 8 epochs.
- **Which metric matters:** For this kind of task recall is the most relevant metric, because a missed tumour (false negative) is more costly than a false alarm that further testing would clear.
- **Confusion:** Glioma images misclassified as meningioma were the most common error for the CNN and both pretrained models. For the MLP the largest confusion ran the other way, meningioma predicted as glioma. A possible reason is that both tumour types can occur in overlapping brain regions, whereas pituitary tumours are localised to one site.

This is an educational comparison of training strategies on this dataset, not a validated diagnostic tool.
