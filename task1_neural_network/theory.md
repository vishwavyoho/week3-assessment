Task 1 – Neural Network Fundamentals

Manual Gradient Calculation

Given:

- w = 1
- x = 2
- b = 0
- t = 10

Loss function:

L = (wx + b − t)²

L = (1 × 2 + 0 − 10)²

L = 64

Gradient with respect to w:

dL/dw = 2(wx + b − t) × x

dL/dw = 2(−8) × 2 = −32

Gradient with respect to b:

dL/db = 2(wx + b − t)

dL/db = 2(−8) = −16

The manually calculated gradients match the PyTorch Autograd results.

Dropout

Dropout randomly disables some neurons during training to prevent overfitting. It helps the model generalize better to unseen data.

Batch Normalization

Batch Normalization normalizes intermediate activations during training. It improves training stability and can help the network converge faster.

Early Stopping

Early stopping stops training when validation performance stops improving. It helps prevent overfitting and unnecessary computation.

Learning Rate Comparison

- LR = 0.01: Small weight updates can result in slow learning.
- LR = 0.5: Moderate weight updates can provide effective convergence.
- LR = 5: Large weight updates may cause instability or poor convergence.

The actual learning behaviour is observed using the generated loss curve.
