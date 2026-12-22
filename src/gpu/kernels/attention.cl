/**
 * One linear projection of the attention layer.
 * `weights` and `biases` hold the packed [Q, K, V, O] blocks, so `block` picks the projection:
 *   0 = Q, 1 = K, 2 = V, 3 = O.
 * output[token][column] = bias[column] + sum_i input[token][i] * weights[i][column]
 */
__kernel void attention_project(
    __global const float* input,
    __global const float* weights,
    __global const float* biases,
    __global float* output,
    const int block,
    const int embedDim,
    const int seqLen)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int weightOffset = block * embedDim * embedDim;
    int biasOffset = block * embedDim;

    float value = biases[biasOffset + column];
    for (int i = 0; i < embedDim; ++i) {
        value += input[token * embedDim + i] * weights[weightOffset + i * embedDim + column];
    }
    output[token * embedDim + column] = value;
}

/**
 * Raw attention scores for every head:
 *   scores[head][query][key] = sum_d Q[query][head*headDim + d] * K[key][head*headDim + d]
 */
__kernel void attention_scores(
    __global const float* q,
    __global const float* k,
    __global float* scores,
    const int embedDim,
    const int seqLen,
    const int headDim)
{
    int query = get_global_id(0);
    int key = get_global_id(1);
    int head = get_global_id(2);
    if (query >= seqLen || key >= seqLen) return;

    int headOffset = head * headDim;
    float value = 0.0f;
    for (int d = 0; d < headDim; ++d) {
        value += q[query * embedDim + headOffset + d] * k[key * embedDim + headOffset + d];
    }
    scores[(head * seqLen + query) * seqLen + key] = value;
}

/**
 * Causal mask, scale by dkRoot and row-wise softmax for every head.
 * Each work item handles one [query] row, matching Softmax() in the JS implementation.
 */
__kernel void attention_softmax(
    __global const float* rawScores,
    __global float* softmaxScores,
    const int seqLen,
    const int numHeads,
    const float dkRoot,
    const int causal)
{
    int row = get_global_id(0); // head * seqLen + query
    if (row >= numHeads * seqLen) return;

    int query = row % seqLen;
    int rowOffset = row * seqLen;

    float maxValue = -3.402823e+38f;
    for (int key = 0; key < seqLen; ++key) {
        float value = rawScores[rowOffset + key];
        if (causal && key > query) value = -1e9f;
        maxValue = fmax(maxValue, value / dkRoot);
    }

    float sum = 0.0f;
    for (int key = 0; key < seqLen; ++key) {
        float value = rawScores[rowOffset + key];
        if (causal && key > query) value = -1e9f;
        sum += exp(value / dkRoot - maxValue);
    }

    for (int key = 0; key < seqLen; ++key) {
        float value = rawScores[rowOffset + key];
        if (causal && key > query) value = -1e9f;
        softmaxScores[rowOffset + key] = exp(value / dkRoot - maxValue) / sum;
    }
}

/**
 * Head context: mhaOutput[token][column] = sum_key S[head][token][key] * V[key][column]
 */
__kernel void attention_context(
    __global const float* softmaxScores,
    __global const float* v,
    __global float* mhaOutput,
    const int embedDim,
    const int seqLen,
    const int headDim)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int head = column / headDim;
    int rowOffset = (head * seqLen + token) * seqLen;

    float value = 0.0f;
    for (int key = 0; key < seqLen; ++key) {
        value += softmaxScores[rowOffset + key] * v[key * embedDim + column];
    }
    mhaOutput[token * embedDim + column] = value;
}

/**
 * dMhaOutput = incomingDelta * transpose(O_weights)
 */
__kernel void attention_backward_dmha(
    __global const float* incomingDelta,
    __global const float* weights,
    __global float* dMhaOutput,
    const int embedDim,
    const int seqLen)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int oWeightOffset = 3 * embedDim * embedDim;
    float value = 0.0f;
    for (int output = 0; output < embedDim; ++output) {
        value += incomingDelta[token * embedDim + output] * weights[oWeightOffset + column * embedDim + output];
    }
    dMhaOutput[token * embedDim + column] = value;
}

// dS read from one head: dot product of dMhaOutput[query] and V[key] inside the head slice
inline float attention_head_dot(
    __global const float* dMhaOutput,
    __global const float* v,
    const int query,
    const int key,
    const int headOffset,
    const int embedDim,
    const int headDim)
{
    float value = 0.0f;
    for (int d = 0; d < headDim; ++d) {
        value += dMhaOutput[query * embedDim + headOffset + d] * v[key * embedDim + headOffset + d];
    }
    return value;
}

/**
 * Softmax derivative, scale by dkRoot and causal mask for every head row.
 * dS = dMhaOutput * transpose(V) is computed on the fly inside the head slice.
 */
__kernel void attention_backward_dsoftmax(
    __global const float* softmaxScores,
    __global const float* dMhaOutput,
    __global const float* v,
    __global float* gradScores,
    const int embedDim,
    const int seqLen,
    const int numHeads,
    const int headDim,
    const float dkRoot,
    const int causal)
{
    int row = get_global_id(0); // head * seqLen + query
    if (row >= numHeads * seqLen) return;

    int head = row / seqLen;
    int query = row % seqLen;
    int headOffset = head * headDim;
    int rowOffset = row * seqLen;

    // dot = sum_key dS[key] * S[key] for this row
    float dot = 0.0f;
    for (int key = 0; key < seqLen; ++key) {
        float dS = attention_head_dot(dMhaOutput, v, query, key, headOffset, embedDim, headDim);
        dot += dS * softmaxScores[rowOffset + key];
    }

    for (int key = 0; key < seqLen; ++key) {
        float dS = attention_head_dot(dMhaOutput, v, query, key, headOffset, embedDim, headDim);
        float dScaled = softmaxScores[rowOffset + key] * (dS - dot);
        if (causal && key > query) dScaled = 0.0f;
        gradScores[rowOffset + key] = dScaled / dkRoot;
    }
}

/**
 * dV[token][column] = sum_query S[head][query][token] * dMhaOutput[query][column]
 */
__kernel void attention_backward_dv(
    __global const float* softmaxScores,
    __global const float* dMhaOutput,
    __global float* dV,
    const int embedDim,
    const int seqLen,
    const int headDim)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int head = column / headDim;
    float value = 0.0f;
    for (int query = 0; query < seqLen; ++query) {
        value += softmaxScores[(head * seqLen + query) * seqLen + token] * dMhaOutput[query * embedDim + column];
    }
    dV[token * embedDim + column] = value;
}

/**
 * dQ[token][column] = sum_key gradScores[head][token][key] * K[key][column]
 */
__kernel void attention_backward_dq(
    __global const float* gradScores,
    __global const float* k,
    __global float* dQ,
    const int embedDim,
    const int seqLen,
    const int headDim)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int head = column / headDim;
    int rowOffset = (head * seqLen + token) * seqLen;

    float value = 0.0f;
    for (int key = 0; key < seqLen; ++key) {
        value += gradScores[rowOffset + key] * k[key * embedDim + column];
    }
    dQ[token * embedDim + column] = value;
}

/**
 * dK[token][column] = sum_query gradScores[head][query][token] * Q[query][column]
 */
__kernel void attention_backward_dk(
    __global const float* gradScores,
    __global const float* q,
    __global float* dK,
    const int embedDim,
    const int seqLen,
    const int headDim)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int head = column / headDim;
    float value = 0.0f;
    for (int query = 0; query < seqLen; ++query) {
        value += gradScores[(head * seqLen + query) * seqLen + token] * q[query * embedDim + column];
    }
    dK[token * embedDim + column] = value;
}

/**
 * dX[token][column] = sum_e (dQ*Q_weights^T + dK*K_weights^T + dV*V_weights^T)
 * The projection weights are read from the packed blocks 0, 1 and 2.
 */
__kernel void attention_backward_dx(
    __global const float* dQ,
    __global const float* dK,
    __global const float* dV,
    __global const float* weights,
    __global float* dX,
    const int embedDim,
    const int seqLen)
{
    int token = get_global_id(0);
    int column = get_global_id(1);
    if (token >= seqLen || column >= embedDim) return;

    int matrixSize = embedDim * embedDim;
    float value = 0.0f;
    for (int e = 0; e < embedDim; ++e) {
        int weightIndex = column * embedDim + e;
        value += dQ[token * embedDim + e] * weights[weightIndex];
        value += dK[token * embedDim + e] * weights[matrixSize + weightIndex];
        value += dV[token * embedDim + e] * weights[2 * matrixSize + weightIndex];
    }
    dX[token * embedDim + column] = value;
}

/**
 * Accumulates the weight and bias gradients of Q, K, V and O blocks.
 * `block` selects the projection: 0 = Q, 1 = K, 2 = V, 3 = O (uses mhaOutput and dMhaOutput).
 * The gradients are accumulated with `+=` into the shared buffers read by the optimizer.
 */
__kernel void accumulate_attention_weight_and_bias_grads(
    __global const float* input,
    __global const float* mhaOutput,
    __global const float* dQ,
    __global const float* dK,
    __global const float* dV,
    __global const float* dMhaOutput,
    __global float* weightGrads,
    __global float* biasGrads,
    const int embedDim,
    const int seqLen)
{
    int block = get_global_id(0);
    int inputIndex = get_global_id(1);
    int outputIndex = get_global_id(2);
    if (block >= 4 || inputIndex >= embedDim || outputIndex >= embedDim) return;

    float sum = 0.0f;
    float biasSum = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        float activation = block == 3
            ? mhaOutput[t * embedDim + inputIndex]
            : input[t * embedDim + inputIndex];
        float delta = block == 0
            ? dQ[t * embedDim + outputIndex]
            : (block == 1
                ? dK[t * embedDim + outputIndex]
                : (block == 2
                    ? dV[t * embedDim + outputIndex]
                    : dMhaOutput[t * embedDim + outputIndex]));
        sum += activation * delta;
        biasSum += delta;
    }
    weightGrads[block * embedDim * embedDim + inputIndex * embedDim + outputIndex] += sum;
    if (inputIndex == 0) {
        biasGrads[block * embedDim + outputIndex] += biasSum;
    }
}
