# DKA and mHC: architecture guide

## 2. Architecture guide

An adapter changes a feature map inside the CNN. A neck changes the pooled image description before classification.
Our DKA and mHC additions act at these two different locations.

| Term | Meaning in this notebook |
|---|---|
| Feature map | A grid of learned image features. It retains spatial positions. |
| Channel | One component of that feature representation. A channel is not a disease label. |
| 1×1 projection | A learned mix of channels at each position. It changes the channel count. |
| Depthwise convolution | A spatial filter applied separately to each channel. |
| Residual shortcut | The input passes around a branch and is added to the branch's learned correction. |
| Pooling | Averaging a feature grid into one number per channel. |
| Stream | One feature vector carried through the mHC neck. |
| MLP | A small feature-update network: two linear layers with a GELU activation between them. |
| Router | A learned projection that calculates weights for combining and distributing streams. |
| GELU | A nonlinear activation. It adds no trainable weights. |

### 2.1 The common CNN and the two insertion points

The CNN contains **five blocks, with two convolution layers per block: ten convolutions in total**.
Each convolution uses a 3×3 kernel, followed by BatchNorm and ReLU. Each block ends with 2×2 max pooling.
The final global average pool converts the 256×7×7 map into one 256-number vector per image.
Dropout then precedes a five-output linear classifier. Evaluation applies a sigmoid to each output independently.

![Model overview. Read the first row left to right, then the second row right to left. DKA acts before block 5; mHC acts after pooling.](figures/paper_ideas/cnn_module_locations.png)

Model overview. Read the first row left to right, then the second row right to left. DKA acts before block 5; mHC acts after pooling.

### 2.2 DKA: original purpose and our use

**Original method.** The DKA paper addresses adaptation of pretrained vision models, including medical imaging with limited labels.
Its large spatial filter seeks broad context, while its small filter retains local detail.
The authors freeze pretrained model weights and train adapters plus the task head in their adapter-tuning setup.
For classification, the module uses width 16, parallel 51×51 and 5×5 depthwise filters, and a residual shortcut.
The number and location of adapters depend on the backbone; DKA is not a fixed-depth standalone classifier.
See [DKA, sections 3 and 4](https://arxiv.org/html/2602.18888v1#S3).

**Our adaptation.** We insert **one DKA module** between CNN blocks 4 and 5.
The input has shape `batch × 256 × 14 × 14`. The output has the same shape.
Our 1×1 convolutions implement the down/up projections directly on the CNN grid, without reshaping transformer tokens.
The DKA and the entire CNN train together from random weights.

**Intended role here.** This branch adds broad and local spatial processing to the learned CNN features before the final convolution block.
That is the architectural reason for adding it. It does not guarantee better retinal classification.

![DKA structure in our CNN. The 51×51 and 5×5 filters run in parallel. Their sum passes through GELU and an up-projection before the residual addition.](figures/paper_ideas/dka_structure.png)

DKA structure in our CNN. The 51×51 and 5×5 filters run in parallel. Their sum passes through GELU and an up-projection before the residual addition.

**DKA has four trainable convolution layers, not four layers in a straight line.**
The longest added path crosses three convolutions: down-projection, one depthwise branch, and up-projection.
There is one GELU, one branch sum, and one residual sum.

| Operation | Input → output | Why it is present | Parameters |
|---|---|---|---:|
| 1×1 down-projection | 256 channels → 16 | Reduce the cost of spatial filtering | 4,112 |
| Depthwise 51×51 | 16 → 16, same grid | Add broad spatial context | 41,632 |
| Depthwise 5×5, parallel to 51×51 | 16 → 16, same grid | Add local spatial detail | 416 |
| Sum branches, then GELU | 16 → 16 | Combine both scales and apply a nonlinearity | 0 |
| 1×1 up-projection | 16 → 256 | Return the branch to the CNN channel count | 4,352 |
| Add original input | 256 → 256 | Learn a correction while preserving a shortcut | 0 |
| **Total** | **256×14×14 → 256×14×14** | **One DKA module** | **50,512** |

The 51×51 kernel is larger than the 14×14 feature grid. Zero padding preserves the grid size.
This means the kernel cannot access image features outside the available grid. Its theoretical size does not create new image information.
Both depthwise branches preserve height and width, using padding 25 and 2.
The final up-projection starts at zero, so the adapter initially returns its input.

The computation is:

```text
reduced = down_1x1(x)
spatial_update = depthwise_51(reduced) + depthwise_5(reduced)
output = x + up_1x1(GELU(spatial_update))
```

### 2.3 mHC: original purpose and our use

**Original method.** The mHC paper studies connections in deep language models.
It carries multiple residual streams and learns maps that combine, distribute, and mix them around network transformations.
Unconstrained mixing can amplify or attenuate signals across depth.
The method constrains the residual mixing matrix to nonnegative entries with row and column sums approaching one.
The reported implementation uses four streams and 20 Sinkhorn iterations.
This is a connection scheme, not a fixed four-layer classifier.
See [mHC, introduction and section 4](https://arxiv.org/html/2512.24880v2#S4).

**Our adaptation.** We build a **four-block mHC neck** after the CNN's global average pool.
We repeat each 256-number image vector into four streams, process them through four blocks, and average the outputs.
The four-block depth and the 256→64→256 MLP are choices in our retinal implementation.
There is no language-model backbone or attention layer in this neck.

**Intended role here.** The neck learns how to combine and update alternative versions of the pooled image description.
It changes feature routing after spatial pooling. It does not apply large image filters or restore the pooled spatial grid.

![mHC neck structure. Four streams pass through four blocks, then stream averaging returns one 256-number vector to the classifier.](figures/paper_ideas/mhc_neck_structure.png)

mHC neck structure. Four streams pass through four blocks, then stream averaging returns one 256-number vector to the classifier.

### 2.4 Inside each mHC block

Each block computes three maps from the current streams. The names describe their jobs:

| Map | Shape per image | Job |
|---|---|---|
| `H_pre` | 1×4 | Combine the four streams into one 256-number vector for the MLP |
| `H_post` | 1×4 | Distribute the MLP update back to the four streams |
| `H_res` | 4×4 | Mix the existing streams on the shortcut path |

The router flattens `4×256` values into 1,024 values, applies non-affine RMS normalization, and projects 1,024→24.
Those 24 values split into 4 pre-map values, 4 post-map values, and 16 residual-map values.
The block also learns 24 static biases and three scalar gates. Each gate starts at 0.01.
The pre-map uses sigmoid weights. The post-map uses twice the sigmoid weights.
The residual map uses 20 alternating row/column normalizations in float32.
These steps constrain the shortcut mixing. They do not guarantee that the complete model will train better or avoid overfitting.

![One mHC block. The upper path learns an update. The lower path mixes existing streams. The router supplies the weights for all three purple map operations.](figures/paper_ideas/mhc_block_structure.png)

One mHC block. The upper path learns an update. The lower path mixes existing streams. The router supplies the weights for all three purple map operations.

**One mHC block contains two feature-update linear layers and one router linear layer.**
The MLP is shared across the combined stream input. We do not create a separate CNN or MLP for each stream.

| Component of one block | Shape or operation | Parameters |
|---|---|---:|
| Feature normalization | LayerNorm over 256 values | 512 |
| First MLP layer | Linear 256→64 | 16,448 |
| GELU | Nonlinearity | 0 |
| Second MLP layer | Linear 64→256 | 16,640 |
| Router normalization | Non-affine RMSNorm over 1,024 values | 0 |
| Router projection | Linear 1,024→24, without bias | 24,576 |
| Static map biases | 4 + 4 + 16 values | 24 |
| Scalar gates | One gate per map | 3 |
| **One block** | **Two MLP layers + one router layer** | **58,203** |
| **Four blocks** | **Eight MLP layers + four router layers** | **232,812** |

The complete neck also has four LayerNorms and four non-affine RMSNorms.
Repeating and averaging streams add no trainable parameters.
Each MLP's second layer starts at zero. With equal initial streams, the neck initially preserves the pooled input within numerical tolerance.

The router projection starts with Xavier-uniform weights. Its three scalar gates start at 0.01.
The static pre-map target is 0.25 per stream, and the static post-map target is 1 per stream.
The static residual target keeps 99% of each stream and adds a 1% uniform mix across streams.
The dynamic router can perturb these targets. The zero MLP output keeps the initial complete neck output unchanged within tolerance.

The computation in one block is:

```text
combined = H_pre @ streams
update = Linear_64_to_256(GELU(Linear_256_to_64(LayerNorm(combined))))
new_streams = H_res @ streams + transpose(H_post) @ update
```

The neck repeats this block four times, then averages the four streams.

### 2.5 Layer counts in the complete models

This table counts convolution and linear modules. Normalizations, activations, additions, and pooling are listed separately to avoid ambiguous layer totals.

| Full model | CNN convolutions | Added DKA convolutions | Added MLP linear layers | Added router linear layers | Classifier linear layers | Total parameters |
|---|---:|---:|---:|---:|---:|---:|
| Tuned CNN | 10 | 0 | 0 | 0 | 1 | 2,355,173 |
| Tuned CNN + DKA | 10 | 4 | 0 | 0 | 1 | 2,405,685 |
| Tuned CNN + mHC | 10 | 0 | 8 | 4 | 1 | 2,587,985 |
| Tuned CNN + DKA + mHC | 10 | 4 | 8 | 4 | 1 | 2,638,497 |

Each model also has ten CNN BatchNorm layers, ten ReLUs, five max pools, one global average pool, and one dropout.
DKA adds one GELU and two additions. The mHC neck adds four GELUs, four LayerNorms, and four non-affine RMSNorms.
The CPU architecture audit in section 4 reads these counts and tensor shapes from the actual `cnn_lib.py` implementation.

### 2.6 Intended effects and the results we measured

| Addition | What our code does | Intended benefit | Observed five-fold result |
|---|---|---|---|
| DKA alone | Apply two spatial filters to reduced feature maps and add a correction | Broader context with local detail | Mean test AUC 0.8843; tuned CNN alone 0.8992 |
| mHC alone | Route and update four pooled feature streams | Useful feature combinations with constrained shortcut mixing | Mean test AUC 0.8939 |
| DKA + mHC | Apply DKA before block 5 and mHC after pooling | Combine spatial processing and pooled-feature routing | Mean test AUC 0.8848 |

These scores describe this CNN experiment. They do not reproduce the original pretrained-adapter or language-model training settings.
We did not measure learned receptive fields, learned router maps, or language-model training stability.
The diagrams describe operations and intended roles. AUC alone does not reveal which retinal structures a module learned to use.
The additions did not exceed the tuned CNN's mean test AUC here. This single-seed experiment does not establish a statistically reliable difference.