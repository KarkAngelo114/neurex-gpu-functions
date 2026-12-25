typedef __global const float* floatBuffer_ptr;
typedef __global float* mutableBuffer_ptr;

void MatMul(floatBuffer_ptr x, floatBuffer_ptr w, floatBuffer_ptr b, mutableBuffer_ptr outputBufferSource, int inputSize, int outputSize, int col) {

    float sum = b[col];

    for (int i = 0; i < inputSize; i++) {
        sum += x[i] * w[i * outputSize + col];
    }

    outputBufferSource[col] = sum;
}

float dotProduct(floatBuffer_ptr x, floatBuffer_ptr mat, int inputSize, int outputSize, int col) {
    float sum = 0.0f;

    for (int i = 0; i < inputSize; i++) {
        sum += x[i] * mat[i * outputSize + col];
    }

    return sum;
}

// Projects input to QKV
__kernel void projectQKV(
    __global const float* input,
    __global const float* w,
    __global const float* b,
    __global float* Q,
    __global float* K,
    __global float* V,
    const int seqLen,
    const int embedDim
) {
    int t = get_global_id(0);
    int e = get_global_id(1);

    if (t >= seqLen || e >= embedDim) return;

    // Unpack QKV weights and biases
    int matrixSize = embedDim * embedDim;

    floatBuffer_ptr Q_w = w;
    floatBuffer_ptr K_w = w + matrixSize;
    floatBuffer_ptr V_w = w + matrixSize * 2;
    floatBuffer_ptr Q_b = b;
    floatBuffer_ptr K_b = b + embedDim;
    floatBuffer_ptr V_b = b + embedDim * 2;

    // QKV output buffer slices
    int offset = t * embedDim;
    mutableBuffer_ptr q = Q + offset;
    mutableBuffer_ptr k = K + offset;
    mutableBuffer_ptr v = V + offset;

    // Slice input into chunks
    floatBuffer_ptr inputFeature = input + offset;

    // Run matmul for column `e` to get QKV
    MatMul(inputFeature, Q_w, Q_b, q, embedDim, embedDim, e);
    MatMul(inputFeature, K_w, K_b, k, embedDim, embedDim, e);
    MatMul(inputFeature, V_w, V_b, v, embedDim, embedDim, e);
}

// transpose function
__kernel void transpose2D(
    __global const float* matrix,
    __global float* output,
    const int rows,
    const int cols
) {

    int r = get_global_id(0);
    int c = get_global_id(1);

    if (r >= rows || c >= cols) return;

    output[c * rows + r] = matrix[r * cols + c];

}

// scale-dot-product
__kernel void scaleDotProduct(
    __global const float* Q,
    __global const float* K_transposed,
    __global float* S,
    const float dkRoot,
    const int seqLen,
    const int embedDim
) {
    int i = get_global_id(0);
    int j = get_global_id(1);

    if (i >= seqLen || j >= seqLen) return;

    floatBuffer_ptr q = Q + i * embedDim;
    int score_index = i * seqLen + j;

    S[score_index] = dotProduct(q, K_transposed, embedDim, seqLen, j) / dkRoot;
}

__kernel void applyCausalMask(
    __global float* scores,
    const int seqLen,
    const float causalVal
) {

    int i = get_global_id(0);
    int j = get_global_id(1);

    if (i >= seqLen || j >= seqLen) return;
    if (j > i) {
        scores[i * seqLen + j] = causalVal;
    }
}

__kernel void applySoftmax(
    __global float* scores,
    const int seqLen,
    __local float* scratch
) {
    int row = get_group_id(0);
    int lane = get_local_id(0);
    int laneCount = get_local_size(0);
    int rowOffset = row * seqLen;

    float localMax = -INFINITY;
    for (int col = lane; col < seqLen; col += laneCount) {
        localMax = fmax(localMax, scores[rowOffset + col]);
    }

    scratch[lane] = localMax;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = laneCount / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] = fmax(scratch[lane], scratch[lane + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rowMax = scratch[0];
    float localSum = 0.0f;

    for (int col = lane; col < seqLen; col += laneCount) {
        int index = rowOffset + col;
        float value = exp(scores[index] - rowMax);
        scores[index] = value;
        localSum += value;
    }

    scratch[lane] = localSum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = laneCount / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rowSum = scratch[0];
    for (int col = lane; col < seqLen; col += laneCount) {
        scores[rowOffset + col] /= rowSum;
    }
}

// Generic batched dot product. Reusable by forward and backward passes.
// x has shape [rows, inputSize], mat has shape [inputSize, outputSize].
// output[r * outputSize + o] = sum_i x[r * inputSize + i] * mat[i * outputSize + o]
__kernel void batchedDotProduct(
    __global const float* mat,
    __global const float* x,
    __global float* output,
    const int rows,
    const int inputSize,
    const int outputSize
) {

    int r = get_global_id(0);
    int o = get_global_id(1);

    if (r >= rows || o >= outputSize) return;

    floatBuffer_ptr xRow = x + r * inputSize;
    float sum = 0.0f;

    for (int i = 0; i < inputSize; i++) {
        sum += xRow[i] * mat[i * outputSize + o];
    }

    output[r * outputSize + o] = sum;
}

// Backward pass of row-wise softmax with optional causal masking.
// scores holds the softmax probabilities. dScoresIn holds the gradient with respect
// to the scaled scores. output[row][col] = scores[row][col] * (dScoresIn[row][col] - dot) / scale.
// dot = sum_k scores[row][k] * dScoresIn[row][k]. Entries past the diagonal are zeroed
// when causalMask is enabled.
__kernel void softmaxBackward(
    __global const float* scores,
    __global const float* dScoresIn,
    __global float* output,
    const int rows,
    const int cols,
    const float scale,
    const int causalMask,
    __local float* scratch
) {
    int row = get_group_id(0);
    int lane = get_local_id(0);
    int laneCount = get_local_size(0);
    int rowOffset = row * cols;
    int validRow = row < rows;

    float partial = 0.0f;
    if (validRow) {
        for (int col = lane; col < cols; col += laneCount) {
            partial += scores[rowOffset + col] * dScoresIn[rowOffset + col];
        }
    }

    scratch[lane] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = laneCount / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rowDot = scratch[0];
    if (validRow) {
        for (int col = lane; col < cols; col += laneCount) {
            float value = scores[rowOffset + col] * (dScoresIn[rowOffset + col] - rowDot) / scale;
            if (causalMask && col > row) {
                value = 0.0f;
            }
            output[rowOffset + col] = value;
        }
    }
}

// Projects the Q, K, and V gradients back onto the layer input.
// weights has shape [Q_w | K_w | V_w], each block is embedDim x embedDim.
// dX[t][i] = sum_j (Q_w[i][j] * dQ[t][j] + K_w[i][j] * dK[t][j] + V_w[i][j] * dV[t][j])
__kernel void simple_attention_input_gradient(
    __global const float* dQ,
    __global const float* dK,
    __global const float* dV,
    __global const float* weights,
    __global float* dX,
    const int seqLen,
    const int embedDim
) {
    int t = get_global_id(0);
    int i = get_global_id(1);

    if (t >= seqLen || i >= embedDim) return;

    int matrixSize = embedDim * embedDim;
    int weightRowOffset = i * embedDim;
    int gradOffset = t * embedDim;

    float sum = 0.0f;
    for (int j = 0; j < embedDim; j++) {
        sum += weights[weightRowOffset + j] * dQ[gradOffset + j];
        sum += weights[matrixSize + weightRowOffset + j] * dK[gradOffset + j];
        sum += weights[matrixSize * 2 + weightRowOffset + j] * dV[gradOffset + j];
    }

    dX[gradOffset + i] = sum;
}

// Accumulates the Q, K, and V projection weight and bias gradients.
// weightGrads has shape [Q_w | K_w | V_w], each block is embedDim x embedDim.
// biasGrads has shape [Q_b | K_b | V_b], each block has embedDim values.
__kernel void simple_attention_accumulate_projection_grads(
    __global const float* layerInput,
    __global const float* dQ,
    __global const float* dK,
    __global const float* dV,
    __global float* weightGrads,
    __global float* biasGrads,
    const int seqLen,
    const int embedDim
) {
    int i = get_global_id(0);
    int j = get_global_id(1);

    if (i >= embedDim || j >= embedDim) return;

    int matrixSize = embedDim * embedDim;
    int weightOffset = i * embedDim + j;

    float qWeightGrad = 0.0f;
    float kWeightGrad = 0.0f;
    float vWeightGrad = 0.0f;
    float qBiasGrad = 0.0f;
    float kBiasGrad = 0.0f;
    float vBiasGrad = 0.0f;

    for (int t = 0; t < seqLen; t++) {
        int rowOffset = t * embedDim;
        float inputValue = layerInput[rowOffset + i];

        qWeightGrad += inputValue * dQ[rowOffset + j];
        kWeightGrad += inputValue * dK[rowOffset + j];
        vWeightGrad += inputValue * dV[rowOffset + j];

        // Only one column accumulates the bias gradients for each input feature.
        if (j == 0) {
            qBiasGrad += dQ[rowOffset + i];
            kBiasGrad += dK[rowOffset + i];
            vBiasGrad += dV[rowOffset + i];
        }
    }

    weightGrads[weightOffset] += qWeightGrad;
    weightGrads[matrixSize + weightOffset] += kWeightGrad;
    weightGrads[matrixSize * 2 + weightOffset] += vWeightGrad;

    if (j == 0) {
        biasGrads[i] += qBiasGrad;
        biasGrads[embedDim + i] += kBiasGrad;
        biasGrads[embedDim * 2 + i] += vBiasGrad;
    }
}
