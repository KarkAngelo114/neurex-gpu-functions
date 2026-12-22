#include <napi.h>
#include "math-modules/exports.h"

using Float32Array = Napi::Float32Array;
using String = std::string;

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


Napi::Value CoreMultiHeadAttention_CPU(const Napi::Callback& info) {
    Napi::Env env = info.Env();

    Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    Float32Array weights = info[1].As<Napi::Float32Array>();
    Float32Arrayy biases = info[2].As<Napi::Float32Array>();
    int embedDim = info[3].As<Napi::Number>().Int32Value();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    int numHeads = info[5].As<Napi::Number>().Int32Value();
    int headDim = info[6].As<Napi::Number>().Int32Value();
    float dkRoot = info[7].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[8].As<Napi::Boolean>().Value();
    String modelID = info[9].As<Napi::String>().Utf8Value();
    String layerID = info[10].As<Napi::String>().Utf8Value();

    float* input = inputTensor.Data();
    float* w = weights.Data();
    float* b = biases.Data();

    // unpack QKVO weights and biases
    int matrixSize = embedDim * embedDim;
    float* Q_w = w;
    float* K_w = w + matrixSize;
    float* V_w = w + matrixSize * 2;
    float* O_w = w + matrixSize * 3;
    float* Q_b = b;
    float* K_b = b + embedDim;
    float* V_b = b + embedDim * 2;
    float* O_b = b + embedDim * 3;

    int size = seqLen * embedDim;
    int s_per_head_size = numHeads * seqLen * seqLen;
    int scoresPerHead = seqLen * seqLen;

    Float32Array Q = getOrCreateBuffer(env, modelID, layerID, size);
    Float32Array K = getOrCreateBuffer(env, modelID, layerID, size);
    Float32Array V = getOrCreateBuffer(env, modelID, layerID, size);
    Float32Array mhaOutput = getOrCreateBuffer(env, modelID, layerID, size);
    Float32Array finalOutput = getOrCreateBuffer(env, modelID, layerID, size);
    Float32Array S_perHead = getOrCreateBuffer(env, modelID, layerID, s_per_head_size);

    // project input to Query(Q), Key(K), and Value(V)
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int offset = t * embedDim;
        float* input_t = inputTensor.Data() + offset;

        MatMul(input_t, Q_w, Q_b, Q.Data() + offset, embedDim, embedDim); // Q
        MatMul(input_t, K_w, K_b, K.Data() + offset, embedDim, embedDim); // K
        MatMul(input_t, V_w, V_b, V.Data() + offset, embedDim, embedDim); // V

    }

    // process heads independently in parallel
    #pragma omp parallel for
    for (int h = 0; h < numHeads; h++) {
        int headOffset = h * headDim;


    }
}

Napi::Value MHA_Wrapper(const Napi::Callback& info) {
    return CoreMultiHeadAttention_CPU(info);
}

void multiHeadAttention(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreMultiHeadAttention", Napi::Function::New(env, MHA_Wrapper));
}