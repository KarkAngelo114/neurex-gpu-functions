#include <napi.h>
#include <omp.h>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include "math-modules/exports.h"
#include "global_activations/global_activations.h"

using Float32Array = Napi::Float32Array;
using String = std::string;
using Object = Napi::Object;

static void applyCausalMask(float* scores, int seqLen, float maskValue) {
    for (int i = 0; i < seqLen; i++) {
        #pragma omp unroll partial(4)
        for (int j = i + 1; j < seqLen; j++) {
            scores[i * seqLen + j] = maskValue;
        }
    }
}

static void softmax(const float* input, int length, float* output) {
    float maxVal = input[0];
    #pragma omp unroll partial(4)
    for (int i = 1; i < length; i++) {
        maxVal = std::max(maxVal, input[i]);
    }

    float sum = 0.0f;
    #pragma omp unroll partial(4)
    for (int i = 0; i < length; i++) {
        output[i] = std::exp(input[i] - maxVal);
        sum += output[i];
    }

    #pragma omp unroll partial(4)
    for (int i = 0; i < length; i++) {
        output[i] /= sum;
    }
}

Napi::Value CoreSimpleAttention_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    Float32Array weights = info[1].As<Napi::Float32Array>();
    Float32Array biases = info[2].As<Napi::Float32Array>();
    int embedDim = info[3].As<Napi::Number>().Int32Value();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    float dkRoot = info[5].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[6].As<Napi::Boolean>().Value();

    float* w = weights.Data();
    float* b = biases.Data();

    // prepare buffers for outputs
    Float32Array Q = Float32Array::New(env, seqLen * embedDim);
    Float32Array K = Float32Array::New(env, seqLen * embedDim);
    Float32Array K_transposed = Float32Array::New(env, seqLen * embedDim);
    Float32Array V = Float32Array::New(env, seqLen * embedDim);
    Float32Array S = Float32Array::New(env, seqLen * seqLen);
    Float32Array output = Float32Array::New(env, seqLen * embedDim);
    
    // unpack QKV weights and biases
    int matrixSize = embedDim * embedDim;
    float* Q_w = w;
    float* K_w = w + matrixSize;
    float* V_w = w + matrixSize * 2;
    float* Q_b = b;
    float* K_b = b + embedDim;
    float* V_b = b + embedDim * 2;

    // project input to Query(Q), Key(K), and Value(V)
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int offset = t * embedDim;
        float* input_t = inputTensor.Data() + offset;

        MatMul(input_t, Q_w, Q_b, Q.Data() + offset, embedDim, embedDim); // Q
        MatMul(input_t, K_w, K_b, K.Data() + offset, embedDim, embedDim); // K
        MatMul(input_t, V_w, V_b, V.Data() + offset, embedDim, embedDim); // V

    }

    // transpose K
    transpose2D(K.Data(), seqLen, embedDim, K_transposed.Data());

    // perform scale-dot product
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int embedding_offset = t * embedDim;
        int seqLen_offset = t * seqLen;

        float* Qrow = Q.Data() + embedding_offset;
        float* scoreRow = S.Data() + seqLen_offset;

        linear_matrix(Qrow, K_transposed.Data(), scoreRow, embedDim, seqLen);
        scale(scoreRow, seqLen, dkRoot);
    }

    // apply causal masking if enabled
    if (useCausalMasking) {
        applyCausalMask(S.Data(), seqLen, -1e9f);
    }

    // apply softmax for each scores
    #pragma omp parallel for
    for (int s = 0; s < seqLen; s++) {
        int offset = s * seqLen;
        float* scoreRow = S.Data() + offset;
        softmax(scoreRow, seqLen, scoreRow);
    }

    // perform dot product with weighted V and softmax probability scores for the final output
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int scoreOffset = t * seqLen;
        int outputOffset = t * embedDim;

        float* scoreRow = S.Data() + scoreOffset;
        linear_matrix(scoreRow, V.Data(), output.Data() + outputOffset, seqLen, embedDim);
    }

    
    Object result = Object::New(env);
    result.Set("X", inputTensor);
    result.Set("Q", Q);
    result.Set("K", K);
    result.Set("V", V);
    result.Set("S", S);
    result.Set("output", output);
    return result;
}


Napi::Value SimpleAttention_wrapper(const Napi::CallbackInfo& info) {
    return CoreSimpleAttention_CPU(info);
}


void simple_attention_function(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreSimpleAttention", Napi::Function::New(env, SimpleAttention_wrapper));
}