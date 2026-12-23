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

        dotProduct(Qrow, K_transposed.Data(), scoreRow, embedDim, seqLen);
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
        dotProduct(scoreRow, V.Data(), output.Data() + outputOffset, seqLen, embedDim);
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

Napi::Value CoreSimpleAttentionBackward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array incomingDelta = info[0].As<Napi::Float32Array>();
    Float32Array Q = info[1].As<Napi::Float32Array>();
    Float32Array K = info[2].As<Napi::Float32Array>();
    Float32Array V = info[3].As<Napi::Float32Array>();
    Float32Array S = info[4].As<Napi::Float32Array>();
    Float32Array weights = info[5].As<Napi::Float32Array>();
    Float32Array weightGrads = info[6].As<Napi::Float32Array>();
    Float32Array biasGrads = info[7].As<Napi::Float32Array>();
    Float32Array layerInputs = info[8].As<Napi::Float32Array>(); // this is used for calculating the gradients of QKV weights and biases.
    int embedDim = info[9].As<Napi::Number>().Int32Value();
    int seqLen = info[10].As<Napi::Number>().Int32Value();
    float dkRoot = info[11].As<Napi::Number>().FloatValue();
    bool useCausalMAsking = info[12].As<Napi::Boolean>().Value();


    float* w = weights.Data();
    float* wg = weightGrads.Data();
    float* bg = biasGrads.Data();
    float* layer_inputs = layerInputs.Data();
    float* scores = S.Data();
    float* q = Q.Data();
    float* k = K.Data();
    float* v = V.Data();

    int matrixSize = embedDim * embedDim;
    float* Q_w = w;
    float* K_w = w + matrixSize;
    float* V_w = w + matrixSize * 2;
    float* Q_wg = wg;
    float* K_wg = wg + matrixSize;
    float* V_wg = wg + matrixSize * 2;
    float* Q_bg = bg;
    float* K_bg = bg + embedDim;
    float* V_bg = bg + embedDim * 2;

    Float32Array transposedV = Float32Array::New(env, seqLen * embedDim);
    Float32Array dS = Float32Array::New(env, seqLen * seqLen);
    transpose2D(v, seqLen, embedDim, transposedV.Data());

    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        dotProduct(incomingDelta.Data() + t * embedDim,
            transposedV.Data(),
            dS.Data() + t * seqLen,
            embedDim,
            seqLen
        );
    }

    Float32Array transposedS = Float32Array::New(env, seqLen * seqLen);
    Float32Array dV = Float32Array::New(env, seqLen * embedDim);
    transpose2D(scores, seqLen, seqLen, transposedS.Data());

    #pragma omp parallel for
    for (int k = 0; k < seqLen; k++) {
        dotProduct(
            transposedS.Data() + k * seqLen,
            incomingDelta.Data(),
            dV.Data() + k * embedDim,
            seqLen,
            embedDim
        );
    }

    Float32Array dScaled = Float32Array::New(env, seqLen * seqLen);
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        float dot = 0.0f;
        int rowOffset = t * seqLen;
        float* sRow = scores + rowOffset;
        float* dSRow = dS.Data() + rowOffset;

        for (int j = 0; j < seqLen; j++) {
            dot += sRow[j] * dSRow[j];
        }

        for (int j = 0; j < seqLen; j++) {
            dScaled.Data()[rowOffset + j] = sRow[j] * (dSRow[j] - dot);
            if (useCausalMAsking && j > t) {
                dScaled.Data()[rowOffset + j] = 0.0f;
            }
        }
    }

    Float32Array dScores = Float32Array::New(env, seqLen * seqLen);
    for (int i = 0; i < seqLen * seqLen; i++) {
        dScores.Data()[i] = dScaled.Data()[i] / dkRoot;
    }

    Float32Array dQ = Float32Array::New(env, seqLen * embedDim);
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        dotProduct(
            dScores.Data() + t * seqLen,
            k,
            dQ.Data() + t * embedDim,
            seqLen,
            embedDim
        );
    }

    Float32Array transposedDScores = Float32Array::New(env, seqLen * seqLen);
    Float32Array dK = Float32Array::New(env, seqLen * embedDim);
    transpose2D(dScores.Data(), seqLen, seqLen, transposedDScores.Data());

    #pragma omp parallel for
    for (int kIndex = 0; kIndex < seqLen; kIndex++) {
        dotProduct(
            transposedDScores.Data() + kIndex * seqLen,
            q,
            dK.Data() + kIndex * embedDim,
            seqLen,
            embedDim
        );
    }

    Float32Array transposedQw = Float32Array::New(env, matrixSize);
    Float32Array transposedKw = Float32Array::New(env, matrixSize);
    Float32Array transposedVw = Float32Array::New(env, matrixSize);
    transpose2D(Q_w, embedDim, embedDim, transposedQw.Data());
    transpose2D(K_w, embedDim, embedDim, transposedKw.Data());
    transpose2D(V_w, embedDim, embedDim, transposedVw.Data());

    Float32Array dX = Float32Array::New(env, seqLen * embedDim);
    Float32Array fromQ = Float32Array::New(env, seqLen * embedDim);
    Float32Array fromK = Float32Array::New(env, seqLen * embedDim);
    Float32Array fromV = Float32Array::New(env, seqLen * embedDim);
    
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        float* dQRow = dQ.Data() + t * embedDim;
        float* dKRow = dK.Data() + t * embedDim;
        float* dVRow = dV.Data() + t * embedDim;
        float* dXRow = dX.Data() + t * embedDim;
        int offset = t * embedDim;

        dotProduct(dQRow, transposedQw.Data(), fromQ.Data() + offset, embedDim, embedDim);
        dotProduct(dKRow, transposedKw.Data(), fromK.Data() + offset, embedDim, embedDim);
        dotProduct(dVRow, transposedVw.Data(), fromV.Data() + offset, embedDim, embedDim);

        for (int d = 0; d < embedDim; d++) {
            dXRow[d] = fromQ.Data()[offset + d] + fromK.Data()[offset + d] + fromV.Data()[offset + d];
        }
    }

    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        float* xRow = layer_inputs + t * embedDim;
        float* dQRow = dQ.Data() + t * embedDim;
        float* dKRow = dK.Data() + t * embedDim;
        float* dVRow = dV.Data() + t * embedDim;

        for (int i = 0; i < embedDim; i++) {
            float x = xRow[i];
            int rowOffset = i * embedDim;


            for (int j = 0; j < embedDim; j++) {
                Q_wg[rowOffset + j] += x * dQRow[j];
                K_wg[rowOffset + j] += x * dKRow[j];
                V_wg[rowOffset + j] += x * dVRow[j];
            }
            Q_bg[i] += dQRow[i];
            K_bg[i] += dKRow[i];
            V_bg[i] += dVRow[i];
        }
    }

    Object result = Object::New(env);
    result.Set("delta", dX);
    result.Set("weightGrads", weightGrads);
    result.Set("biasGrads", biasGrads);
    return result;

}

Napi::Value SimpleAttention_wrapper(const Napi::CallbackInfo& info) {
    return CoreSimpleAttention_CPU(info);
}

Napi::Value SimpleAttentionBackward_Wrapper(const Napi::CallbackInfo& info) {
    return CoreSimpleAttentionBackward_CPU(info);
}

void simple_attention_function(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreSimpleAttention", Napi::Function::New(env, SimpleAttention_wrapper));
    exports.Set("CoreSimpleAttentionBackward", Napi::Function::New(env, SimpleAttentionBackward_Wrapper));
}