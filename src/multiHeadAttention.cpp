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

static void attentionDotProduct(float* input, float* matrix, float* output, int inputSize, int outputSize) {
    #pragma omp parallel for
    for (int j = 0; j < outputSize; j++) {
        float sum = 0.0f;
        for (int i = 0; i < inputSize; i++) {
            sum += input[i] * matrix[i * outputSize + j];
        }
        output[j] = sum;
    }
}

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

static void computeAttentionHeadGradients(float* scores, float* query, float* key, float* value, float* headOutputDelta, int seqLen, int headDim, float dkRoot, bool useCausalMasking, float* queryDelta, float* keyDelta, float* valueDelta) {
    
    FloatArray transposedValue(static_cast<size_t>(headDim) * seqLen);
    FloatArray transposedScores(static_cast<size_t>(seqLen) * seqLen);
    FloatArray scoreDelta(static_cast<size_t>(seqLen) * seqLen);
    FloatArray scaledDelta(static_cast<size_t>(seqLen) * seqLen);
    FloatArray scoreGradient(static_cast<size_t>(seqLen) * seqLen);
    FloatArray transposedScoreGradient(static_cast<size_t>(seqLen) * seqLen);
    FloatArray valueGradient(static_cast<size_t>(seqLen) * headDim);

    transpose2D(value, seqLen, headDim, transposedValue.data());
    transpose2D(scores, seqLen, seqLen, transposedScores.data());

    for (int t = 0; t < seqLen; t++) {
        dotProduct(
            headOutputDelta + t * headDim,
            transposedValue.data(),
            scoreDelta.data() + t * seqLen,
            headDim,
            seqLen
        );
    }

    for (int t = 0; t < seqLen; t++) {
        dotProduct(
            transposedScores.data() + t * seqLen,
            headOutputDelta,
            valueGradient.data() + t * headDim,
            seqLen,
            headDim
        );
    }

    for (int t = 0; t < seqLen; t++) {
        const int rowOffset = t * seqLen;
        const float* scoreRow = scores + rowOffset;
        const float* deltaRow = scoreDelta.data() + rowOffset;
        float dot = 0.0f;

        #pragma omp unroll partial(4)
        for (int j = 0; j < seqLen; j++) {
            dot += scoreRow[j] * deltaRow[j];
        }

        #pragma omp unroll partial(4)
        for (int j = 0; j < seqLen; j++) {
            scaledDelta[rowOffset + j] = scoreRow[j] * (deltaRow[j] - dot);
            if (useCausalMasking && j > t) {
                scaledDelta[rowOffset + j] = 0.0f;
            }
        }
    }

    #pragma omp unroll partial(4)
    for (int i = 0; i < seqLen * seqLen; i++) {
        scoreGradient[i] = scaledDelta[i] / dkRoot;
    }

    transpose2D(scoreGradient.data(), seqLen, seqLen, transposedScoreGradient.data());
    for (int t = 0; t < seqLen; t++) {
        dotProduct(
            scoreGradient.data() + t * seqLen,
            key,
            queryDelta + t * headDim,
            seqLen,
            headDim
        );

        dotProduct(
            transposedScoreGradient.data() + t * seqLen,
            query,
            keyDelta + t * headDim,
            seqLen,
            headDim
        );
    }

    #pragma omp unroll partial(4)
    for (int i = 0; i < seqLen * headDim; i++) {
        valueDelta[i] = valueGradient[i];
    }

}

static void accumulateMhaProjectionGradients(const float* queryDelta, const float* keyDelta, const float* valueDelta, const float* outputDelta, const float* mhaOutput, const float* layerInput, float* weightGrads, float* biasGrads, int embedDim, int seqLen ) {

    const size_t matrixSize = static_cast<size_t>(embedDim) * embedDim;
    const float* deltas[] = {queryDelta, keyDelta, valueDelta, outputDelta};
    const float* inputs[] = {layerInput, layerInput, layerInput, mhaOutput};

    for (int t = 0; t < seqLen; t++) {
        const size_t rowOffset = static_cast<size_t>(t) * embedDim;
        for (int block = 0; block < 4; block++) {
            const size_t blockOffset = static_cast<size_t>(block) * matrixSize;
            const size_t biasOffset = static_cast<size_t>(block) * embedDim;

            for (int i = 0; i < embedDim; i++) {
                const float inputValue = inputs[block][rowOffset + i];
                const size_t weightRowOffset = blockOffset + static_cast<size_t>(i) * embedDim;
                
                #pragma omp unroll partial(4)
                for (int j = 0; j < embedDim; j++) {
                    weightGrads[weightRowOffset + j] += inputValue * deltas[block][rowOffset + j];
                }
            }

            #pragma omp unroll partial(4)
            for (int j = 0; j < embedDim; j++) {
                biasGrads[biasOffset + j] += deltas[block][rowOffset + j];
            }
        }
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

            dotProduct(queryRow, transposedK.data(), scoreRow, headDim, seqLen);
            scale(scoreRow, seqLen, dkRoot);
        }

        if (useCausalMasking) {
            applyCausalMask(headScores, seqLen, -1e9f);
        }

        for (int t = 0; t < seqLen; t++) {
            float* scoreRow = headScores + t * seqLen;
            softmax(scoreRow, seqLen, scoreRow);
            dotProduct(scoreRow, headV.data(), mhaOutputData + t * embedDim + headOffset, seqLen, headDim);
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

Napi::Value CoreMultiHeadAttentionBackward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array incomingDelta = info[0].As<Napi::Float32Array>();
    Float32Array weights = info[1].As<Napi::Float32Array>();
    Float32Array Q = info[2].As<Napi::Float32Array>();
    Float32Array K = info[3].As<Napi::Float32Array>();
    Float32Array V = info[4].As<Napi::Float32Array>();
    Float32Array S = info[5].As<Napi::Float32Array>();
    Float32Array mhaOutput = info[6].As<Napi::Float32Array>();
    Float32Array layerInputTensor = info[7].As<Napi::Float32Array>();
    Float32Array weightGrads = info[8].As<Napi::Float32Array>();
    Float32Array biasGrads = info[9].As<Napi::Float32Array>();
    int embedDim = info[10].As<Napi::Number>().Int32Value();
    int seqLen = info[11].As<Napi::Number>().Int32Value();
    int numHeads = info[12].As<Napi::Number>().Int32Value();
    int headDim = info[13].As<Napi::Number>().Int32Value();
    float dkRoot = info[14].As<Napi::Number>().FloatValue();
    bool useCausalMask = info[15].As<Napi::Boolean>().Value();

    float* w = weights.Data();
    float* layerInput = layerInputTensor.Data();
    float* Q_ptr = Q.Data();
    float* K_ptr = K.Data();
    float* V_ptr = V.Data();
    float* scores = S.Data();

    int matrixSize = embedDim * embedDim;
    float* O_w = w + matrixSize * 3;

    FloatArray transposedOWeights(static_cast<size_t>(matrixSize));
    Float32Array dMhaOutput = Float32Array::New(env, seqLen * embedDim);
    Float32Array dQ = Float32Array::New(env, seqLen * embedDim);
    Float32Array dK = Float32Array::New(env, seqLen * embedDim);
    Float32Array dV = Float32Array::New(env, seqLen * embedDim);
    transpose2D(O_w, embedDim, embedDim, transposedOWeights.data());

    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int offset = t * embedDim;
        dotProduct(
            incomingDelta.Data() + offset,
            transposedOWeights.data(),
            dMhaOutput.Data() + offset,
            embedDim,
            embedDim
        );
    }

    #pragma omp parallel for
    for (int h = 0; h < numHeads; h++) {
        const int headOffset = h * headDim;
        const int scoreOffset = h * seqLen * seqLen;
        FloatArray headQ(static_cast<size_t>(seqLen) * headDim);
        FloatArray headK(static_cast<size_t>(seqLen) * headDim);
        FloatArray headV(static_cast<size_t>(seqLen) * headDim);
        FloatArray headOutputDelta(static_cast<size_t>(seqLen) * headDim);
        FloatArray headQDelta(static_cast<size_t>(seqLen) * headDim);
        FloatArray headKDelta(static_cast<size_t>(seqLen) * headDim);
        FloatArray headVDelta(static_cast<size_t>(seqLen) * headDim);

        
        for (int t = 0; t < seqLen; t++) {
            const int headRowOffset = t * headDim;
            const int rowOffset = t * embedDim + headOffset;
            
            #pragma omp unroll partial(4)
            for (int d = 0; d < headDim; d++) {
                headQ[headRowOffset + d] = Q_ptr[rowOffset + d];
                headK[headRowOffset + d] = K_ptr[rowOffset + d];
                headV[headRowOffset + d] = V_ptr[rowOffset + d];
                headOutputDelta[headRowOffset + d] = dMhaOutput.Data()[rowOffset + d];
            }
        }

        computeAttentionHeadGradients(
            scores + scoreOffset,
            headQ.data(),
            headK.data(),
            headV.data(),
            headOutputDelta.data(),
            seqLen,
            headDim,
            dkRoot,
            useCausalMask,
            headQDelta.data(),
            headKDelta.data(),
            headVDelta.data()
        );

        for (int t = 0; t < seqLen; t++) {
            const int headRowOffset = t * headDim;
            const int rowOffset = t * embedDim + headOffset;
            for (int d = 0; d < headDim; d++) {
                dQ.Data()[rowOffset + d] = headQDelta[headRowOffset + d];
                dK.Data()[rowOffset + d] = headKDelta[headRowOffset + d];
                dV.Data()[rowOffset + d] = headVDelta[headRowOffset + d];
            }
        }
    }

    FloatArray transposedQWeights(static_cast<size_t>(matrixSize));
    FloatArray transposedKWeights(static_cast<size_t>(matrixSize));
    FloatArray transposedVWeights(static_cast<size_t>(matrixSize));
    transpose2D(w, embedDim, embedDim, transposedQWeights.data());
    transpose2D(w + matrixSize, embedDim, embedDim, transposedKWeights.data());
    transpose2D(w + matrixSize * 2, embedDim, embedDim, transposedVWeights.data());

    Float32Array dX = Float32Array::New(env, seqLen * embedDim);
    FloatArray fromQ(static_cast<size_t>(embedDim));
    FloatArray fromK(static_cast<size_t>(embedDim));
    FloatArray fromV(static_cast<size_t>(embedDim));

    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        const int offset = t * embedDim;

        dotProduct(dQ.Data() + offset, transposedQWeights.data(), fromQ.data(), embedDim, embedDim);
        dotProduct(dK.Data() + offset, transposedKWeights.data(), fromK.data(), embedDim, embedDim);
        dotProduct(dV.Data() + offset, transposedVWeights.data(), fromV.data(), embedDim, embedDim);

        #pragma omp unroll partial(4)
        for (int d = 0; d < embedDim; d++) {
            dX.Data()[offset + d] = fromQ[d] + fromK[d] + fromV[d];
        }
    }

    accumulateMhaProjectionGradients(
        dQ.Data(),
        dK.Data(),
        dV.Data(),
        dMhaOutput.Data(),
        mhaOutput.Data(),
        layerInput,
        weightGrads.Data(),
        biasGrads.Data(),
        embedDim,
        seqLen
    );

    Napi::Object result = Napi::Object::New(env);
    result.Set("delta", dX);
    result.Set("weightGrads", weightGrads);
    result.Set("biasGrads", biasGrads);
    return result;
}

Napi::Value MHA_Wrapper(const Napi::CallbackInfo& info) {
    return CoreMultiHeadAttention_CPU(info);
}

Napi::Value MHA_backward_wrapper(const Napi::CallbackInfo& info) {
    return CoreMultiHeadAttentionBackward_CPU(info);
}

void multiHeadAttention(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreMultiHeadAttention", Napi::Function::New(env, MHA_Wrapper));
    exports.Set("CoreMultiHeadAttentionBackward", Napi::Function::New(env, MHA_backward_wrapper));
}
