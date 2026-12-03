#include <napi.h>
#include <CL/cl.h>
#include <omp.h>
#include "gpu/gpu_context.h"
#include "globals/globals.h"
#include "functions/functions.h"
#include <vector>
#include <unordered_map>
#include "global_activations/global_activations.h"

using IntArray = std::vector<int>;
using FloatArray = std::vector<float>;
using String = std::string;
using Float32Array = Napi::Float32Array;
using ActivationDerivative = void (*)(Napi::Float32Array&, Napi::Float32Array&);

static IntArray Vectorize(const Napi::Array& arr) {
    IntArray Vector;
    Vector.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); i++) {
        Vector.push_back(arr.Get(i).As<Napi::Number>().Int32Value());
    }
    return Vector;
}

static void RecurrentMatMul(float* input, Float32Array hiddenState, Float32Array z_buffer, int inputSize, int units, float* input_weights, float* recurrent_weights, float* biases) {
    float* output = z_buffer.Data();
    float* prevHiddenState = hiddenState.Data();

    for (int j = 0; j < units; j++) {
        float z = biases[j];

        for (int i = 0; i < inputSize; i++) {
            z += input[i] * input_weights[i * units + j];
        }

        for (int h = 0; h < units; h++) {
            z += prevHiddenState[h] * recurrent_weights[h * units + j];
        }

        output[j] = z;
    }
}

Napi::Value RecurrentForward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array input_array = info[0].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[1].As<Napi::Array>());
    Float32Array weights_array = info[2].As<Napi::Float32Array>(); // [input_weights..., recurrent_weights...]
    Float32Array biases_array = info[3].As<Napi::Float32Array>();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    String activationFunction = info[5].As<Napi::String>().Utf8Value();
    String modelID = info[6].As<Napi::String>().Utf8Value();
    String layerID = info[7].As<Napi::String>().Utf8Value();

    int featureSize = weightShape[0];
    int units = weightShape[1];
    int input_weight_size = featureSize * units;
    int recurrent_weight_Size = units * units;

    std::unordered_map<std::string, void(*)(Napi::Float32Array& referenceDataBuffer, Napi::Float32Array& bufferToWriteOn)> activations = {
        {"linear", LINEAR},
        {"relu", RELU},
        {"sigmoid", SIGMOID},
        {"tanh", TANH},
        {"softmax", SOFTMAX}
    };

    float* input_weights = subarray(env, weights_array, 0, input_weight_size).Data();
    float* recurrent_weights = subarray(env, weights_array, input_weight_size, input_weight_size + recurrent_weight_Size).Data();
    
    Float32Array all_z_values = Float32Array::New(env, seqLen * units);
    Float32Array all_hidden_states = Float32Array::New(env, seqLen * units);
    Float32Array hiddenState = Float32Array::New(env, units);
    Float32Array z_buffer = Float32Array::New(env, units);
    

    // looping through the sequence of input features
    for (int i = 0; i < seqLen; i++) {
        int seq_start = i * featureSize;
        float* inputFeature = subarray(env, input_array, seq_start, seq_start + featureSize).Data();

        RecurrentMatMul(inputFeature, hiddenState, z_buffer, featureSize, units, input_weights, recurrent_weights, biases_array.Data());

        activations[activationFunction](z_buffer, hiddenState);

        writeToBuffer(env, z_buffer, all_z_values, i * units);
        writeToBuffer(env, hiddenState, all_hidden_states, i * units);
    }

    Napi::Object output = Napi::Object::New(env);
    output.Set("activatedOutput", all_hidden_states);
    output.Set("z_values", all_z_values);

    return output;
}

Napi::Value RecurrentBackward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array deltaArray = info[0].As<Napi::Float32Array>();
    Napi::Float32Array layerInput = info[1].As<Napi::Float32Array>();
    Napi::Float32Array zValuesArray = info[2].As<Napi::Float32Array>();
    Napi::Float32Array weights_array = info[3].As<Napi::Float32Array>();
    Napi::Float32Array weightGrads_array = info[4].As<Napi::Float32Array>();
    Napi::Float32Array biasGrads_array = info[5].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[6].As<Napi::Array>());
    int seqLen = info[7].As<Napi::Number>().Int32Value();
    String activationType = info[8].As<Napi::String>().Utf8Value();
    bool returnSequence = info[9].As<Napi::Boolean>().Value();
    bool deltaAlreadyIncludesActivationDerivative = info[10].As<Napi::Boolean>().Value();

    int featureSize = weightShape[0];
    int units = weightShape[1];
    int input_weight_size = featureSize * units;
    int recurrent_weight_Size = units * units;
    int total_weight_size = input_weight_size + recurrent_weight_Size;

    static const std::unordered_map<std::string, ActivationDerivative> activations = {
        {"linear", DLINEAR},
        {"relu", DRELU},
        {"sigmoid", DSIGMOID},
        {"tanh", DTANH}
    };

    auto activationIt = activations.find(activationType);

    float* input_weights = weights_array.Data();
    float* recurrent_weights = input_weights + input_weight_size;
    const float* input = layerInput.Data();
    float* weightGrads = weightGrads_array.Data();
    float* biasGrads = biasGrads_array.Data();

    Float32Array hiddenStates = Float32Array::New(env, seqLen * units);
    Float32Array inputDelta = Float32Array::New(env, seqLen * featureSize);
    Float32Array derivativeBuffer = Float32Array::New(env, units);
    Float32Array deltaBuffer = Float32Array::New(env, units);
    Float32Array totalDeltaBuffer = Float32Array::New(env, units);
    Float32Array futureDeltaBuffer = Float32Array::New(env, units);
    Float32Array zeroState = Float32Array::New(env, units);

    float* inputDeltaData = inputDelta.Data();
    float* deltaFromFuture = futureDeltaBuffer.Data();
    float* delta_t = deltaBuffer.Data();
    float* totalDelta = totalDeltaBuffer.Data();
    float* derivative = derivativeBuffer.Data();

    for (int t = 0; t < seqLen; t++) {
        int offset = t * units;
        Float32Array z_t = subarray(env, zValuesArray, offset, offset + units);
        Float32Array h_t = subarray(env, hiddenStates, offset, offset + units);

        if (activationType == "softmax") {
            SOFTMAX(z_t, h_t);
        } else {
            activationIt->second(z_t, h_t);
        }
    }

    for (int t = seqLen - 1; t >= 0; t--) {
        int timestepOffset = t * units;
        Float32Array z_t = subarray(env, zValuesArray, timestepOffset, timestepOffset + units);
        Float32Array h_t = subarray(env, hiddenStates, timestepOffset, timestepOffset + units);
        bool hasDirectDelta = returnSequence || t == seqLen - 1;
        const float* upperDelta = nullptr;

        if (hasDirectDelta) {
            upperDelta = returnSequence
                ? deltaArray.Data() + timestepOffset
                : deltaArray.Data();
        }

        if (deltaAlreadyIncludesActivationDerivative && hasDirectDelta) {
            if (activationType == "softmax") {
                DSOFTMAX(h_t, futureDeltaBuffer, derivativeBuffer);
            } else {
                activationIt->second(z_t, derivativeBuffer);
                for (int j = 0; j < units; j++) {
                    derivative[j] *= deltaFromFuture[j];
                }
            }

            for (int j = 0; j < units; j++) {
                delta_t[j] = upperDelta[j] + derivative[j];
            }
        } else {
            for (int j = 0; j < units; j++) {
                totalDelta[j] = (hasDirectDelta ? upperDelta[j] : 0.0f) + deltaFromFuture[j];
            }

            if (activationType == "softmax") {
                DSOFTMAX(h_t, totalDeltaBuffer, derivativeBuffer);
            } else {
                activationIt->second(z_t, derivativeBuffer);
                for (int j = 0; j < units; j++) {
                    derivative[j] *= totalDelta[j];
                }
            }

            for (int j = 0; j < units; j++) {
                delta_t[j] = derivative[j];
            }
        }

        int inputOffset = t * featureSize;
        int previousStateOffset = (t - 1) * units;
        const float* previousHiddenState = t == 0
            ? zeroState.Data()
            : hiddenStates.Data() + previousStateOffset;

        for (int i = 0; i < featureSize; i++) {
            float inputGradient = 0.0f;
            int weightRowOffset = i * units;
            for (int j = 0; j < units; j++) {
                inputGradient += input_weights[weightRowOffset + j] * delta_t[j];
                weightGrads[weightRowOffset + j] += input[inputOffset + i] * delta_t[j];
            }
            inputDeltaData[inputOffset + i] = inputGradient;
        }

        for (int i = 0; i < units; i++) {
            float previousHiddenDelta = 0.0f;
            int weightRowOffset = i * units;
            for (int j = 0; j < units; j++) {
                previousHiddenDelta += recurrent_weights[weightRowOffset + j] * delta_t[j];
                weightGrads[input_weight_size + weightRowOffset + j] += previousHiddenState[i] * delta_t[j];
            }
            biasGrads[i] += delta_t[i];
            deltaFromFuture[i] = previousHiddenDelta;
        }
    }

    Napi::Object output = Napi::Object::New(env);
    output.Set("delta", inputDelta);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);
    return output;
}

Napi::Value RecurrentForward_wrapper(const Napi::CallbackInfo& info) {
    return RecurrentForward_CPU(info);
}

Napi::Value RecurrentBackward_wrapper(const Napi::CallbackInfo& info) {
    return RecurrentBackward_CPU(info);
}

void recurrentFunc(const Napi::Env env, const Napi::Object exports) {
   exports.Set("recurrentForward", Napi::Function::New(env, RecurrentForward_wrapper));
   exports.Set("recurrentBackward", Napi::Function::New(env, RecurrentBackward_wrapper));
}