#include <napi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "globals/globals.h"
#include "math-modules/exports.h"

using Float32Array = Napi::Float32Array;
using String = std::string;
using FloatArray = std::vector<float>;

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

Napi::Value CoreMultiHeadAttention_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    Float32Array weights = info[1].As<Napi::Float32Array>();
    Float32Array biases = info[2].As<Napi::Float32Array>();
    int embedDim = info[3].As<Napi::Number>().Int32Value();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    int numHeads = info[5].As<Napi::Number>().Int32Value();
    int headDim = info[6].As<Napi::Number>().Int32Value();
    float dkRoot = info[7].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[8].As<Napi::Boolean>().Value();
    String modelID = info[9].As<Napi::String>().Utf8Value();
    String layerID = info[10].As<Napi::String>().Utf8Value();

    const int64_t matrixSize64 = static_cast<int64_t>(embedDim) * embedDim;
    const int64_t inputSize64 = static_cast<int64_t>(seqLen) * embedDim;
    const int64_t scoresSize64 = static_cast<int64_t>(numHeads) * seqLen * seqLen;
    const int matrixSize = static_cast<int>(matrixSize64);
    const int inputSize = static_cast<int>(inputSize64);
    const int scoresSize = static_cast<int>(scoresSize64);

    float* w = weights.Data();
    float* b = biases.Data();

    // Q, K, V, and O projections are stored consecutively.
    float* Q_w = w;
    float* K_w = w + matrixSize;
    float* V_w = w + matrixSize * 2;
    float* O_w = w + matrixSize * 3;
    float* Q_b = b;
    float* K_b = b + embedDim;
    float* V_b = b + embedDim * 2;
    float* O_b = b + embedDim * 3;

    Float32Array Q = getOrCreateBuffer(env, modelID, layerID + "_mha_Q", inputSize);
    Float32Array K = getOrCreateBuffer(env, modelID, layerID + "_mha_K", inputSize);
    Float32Array V = getOrCreateBuffer(env, modelID, layerID + "_mha_V", inputSize);
    Float32Array mhaOutput = getOrCreateBuffer(env, modelID, layerID + "_mha_output", inputSize);
    Float32Array finalOutput = getOrCreateBuffer(env, modelID, layerID + "_mha_final_output", inputSize);
    Float32Array S_perHead = getOrCreateBuffer(env, modelID, layerID + "_mha_scores", scoresSize);

    float* inputData = inputTensor.Data();
    float* QData = Q.Data();
    float* KData = K.Data();
    float* VData = V.Data();
    float* mhaOutputData = mhaOutput.Data();
    float* finalOutputData = finalOutput.Data();
    float* scoresData = S_perHead.Data();

    // Project every sequence position into Q, K, and V.
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int offset = t * embedDim;
        float* inputRow = inputData + offset;
        MatMul(inputRow, Q_w, Q_b, QData + offset, embedDim, embedDim);
        MatMul(inputRow, K_w, K_b, KData + offset, embedDim, embedDim);
        MatMul(inputRow, V_w, V_b, VData + offset, embedDim, embedDim);
    }

    // Compute attention independently for each head, writing into disjoint output slices.
    const int scoresPerHead = seqLen * seqLen;
    #pragma omp parallel for
    for (int h = 0; h < numHeads; h++) {
        int headOffset = h * headDim;
        int scoresOffset = h * scoresPerHead;
        FloatArray headK(static_cast<size_t>(seqLen) * headDim);
        FloatArray transposedK(static_cast<size_t>(headDim) * seqLen);
        FloatArray headV(static_cast<size_t>(seqLen) * headDim);

        for (int t = 0; t < seqLen; t++) {
            for (int d = 0; d < headDim; d++) {
                headK[t * headDim + d] = KData[t * embedDim + headOffset + d];
                headV[t * headDim + d] = VData[t * embedDim + headOffset + d];
            }
        }

        transpose2D(headK.data(), seqLen, headDim, transposedK.data());

        float* headScores = scoresData + scoresOffset;

        for (int t = 0; t < seqLen; t++) {
            float* scoreRow = headScores + t * seqLen;
            float* queryRow = QData + t * embedDim + headOffset;

            linear_matrix(queryRow, transposedK.data(), scoreRow, headDim, seqLen);
            scale(scoreRow, seqLen, dkRoot);
        }

        if (useCausalMasking) {
            applyCausalMask(headScores, seqLen, -1e9f);
        }

        for (int t = 0; t < seqLen; t++) {
            float* scoreRow = headScores + t * seqLen;
            softmax(scoreRow, seqLen, scoreRow);
            linear_matrix(scoreRow, headV.data(), mhaOutputData + t * embedDim + headOffset, seqLen, headDim);
        }
    }

    // Apply the output projection after concatenating the head outputs.
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        const int offset = t * embedDim;
        MatMul(mhaOutputData + offset, O_w, O_b, finalOutputData + offset, embedDim, embedDim);
    }

    Napi::Object result = Napi::Object::New(env);
    result.Set("X", inputTensor);
    result.Set("Q", Q);
    result.Set("K", K);
    result.Set("V", V);
    result.Set("mhaOutput", mhaOutput);
    result.Set("S_perHead", S_perHead);
    result.Set("finalOutput", finalOutput);
    return result;
}

Napi::Value MHA_Wrapper(const Napi::CallbackInfo& info) {
    return CoreMultiHeadAttention_CPU(info);
}

void multiHeadAttention(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreMultiHeadAttention", Napi::Function::New(env, MHA_Wrapper));
}
