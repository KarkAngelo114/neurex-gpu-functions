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

Napi::Value RecurrentForward_wrapper(const Napi::CallbackInfo& info) {
    return RecurrentForward_CPU(info);
}

void recurrentFunc(const Napi::Env env, const Napi::Object exports) {
   exports.Set("recurrentForward", Napi::Function::New(env, RecurrentForward_wrapper));
}