#include <napi.h>
#include <CL/cl.h>
#include <omp.h>
#include "gpu/gpu_context.h"
#include "globals/globals.h"
#include "functions/functions.h"
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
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

// Queues a non-blocking host-to-device copy. The host pointer is owned by a JS array
// that stays alive for the duration of the call, so the copy can complete asynchronously.
static void EnqueueWrite(cl_command_queue queue, cl_mem buffer, const float* data, size_t elementCount) {
    clEnqueueWriteBuffer(queue, buffer, CL_FALSE, 0, sizeof(float) * elementCount, data, 0, nullptr, nullptr);
}

/**
 * Applies the layer's activation function to one timestep of the sequence. The pre-activation
 * values are read from `zSequence` at `timestepOffset` and the activated values are written back
 * into `hiddenSequence` at the same offset. `zStep` and `hiddenStep` are scratch buffers for the
 * single timestep because the activation kernels work on a contiguous buffer starting at 0.
 */
static void ApplyRecurrentActivation(cl_command_queue queue, cl_kernel activationKernel, const String& activationType, cl_mem zSequence, cl_mem hiddenSequence, cl_mem zStep, cl_mem hiddenStep, int timestepOffset, int units) {
    
    clEnqueueCopyBuffer(queue, zSequence, zStep, sizeof(float) * timestepOffset, 0, sizeof(float) * units, 0, nullptr, nullptr);

    size_t unitsWorkSize = static_cast<size_t>(units);

    if (activationType == "softmax") {
        // softmax needs a full reduction, so it is computed on the host (same as DenseForward_GPU)
        std::vector<float> zValues(units);
        clEnqueueReadBuffer(queue, zStep, CL_TRUE, 0, sizeof(float) * units, zValues.data(), 0, nullptr, nullptr);

        float maxValue = zValues[0];
        for (int j = 1; j < units; j++) maxValue = std::max(maxValue, zValues[j]);

        float sum = 0.0f;
        for (int j = 0; j < units; j++) sum += std::exp(zValues[j] - maxValue);

        clSetKernelArg(activationKernel, 0, sizeof(cl_mem), &zStep);
        clSetKernelArg(activationKernel, 1, sizeof(cl_mem), &hiddenStep);
        clSetKernelArg(activationKernel, 2, sizeof(float), &maxValue);
        clSetKernelArg(activationKernel, 3, sizeof(float), &sum);
        clSetKernelArg(activationKernel, 4, sizeof(int), &units);
    } else {
        clSetKernelArg(activationKernel, 0, sizeof(cl_mem), &zStep);
        clSetKernelArg(activationKernel, 1, sizeof(cl_mem), &hiddenStep);
        clSetKernelArg(activationKernel, 2, sizeof(int), &units);
    }

    clEnqueueNDRangeKernel(queue, activationKernel, 1, nullptr, &unitsWorkSize, nullptr, 0, nullptr, nullptr);
    clEnqueueCopyBuffer(queue, hiddenStep, hiddenSequence, 0, sizeof(float) * timestepOffset, sizeof(float) * units, 0, nullptr, nullptr);
}

Napi::Value RecurrentForward_GPU(const Napi::CallbackInfo& info) {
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
    int inputWeightCount = featureSize * units;
    int totalWeightCount = inputWeightCount + units * units;
    int sequenceStateSize = seqLen * units;
    int inputSize = seqLen * featureSize;

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel recurrentStepKernel = gpu.kernel("recurrent_step");
    cl_kernel activationKernel = gpu.kernel(activationFunction + "_op");

    Napi::Float32Array z_values = getOrCreateBuffer(env, modelID, layerID + "_recurrent_z_values", sequenceStateSize);
    Napi::Float32Array activated_output = getOrCreateBuffer(env, modelID, layerID + "_recurrent_activated_output", sequenceStateSize);

    cl_mem inputBuffer = gpu.getOrCreate_Input(modelID, layerID, static_cast<size_t>(inputSize));
    cl_mem weightsBuffer = gpu.getWeights(modelID, layerID);
    cl_mem biasesBuffer = gpu.getBiases(modelID, layerID);
    cl_mem zSequence = gpu.getOrCreate_Z(modelID, layerID, sequenceStateSize);
    cl_mem hiddenSequence = gpu.getOrCreate_ActivationOutput(modelID, layerID, sequenceStateSize);
    cl_mem zStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_z_step", units);
    cl_mem hiddenStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_hidden_step", units);

    EnqueueWrite(queue, inputBuffer, input_array.Data(), static_cast<size_t>(inputSize));

    size_t unitsWorkSize = static_cast<size_t>(units);

    // the sequence is walked one timestep at a time since h_t depends on h_{t-1}
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int inputOffset = t * featureSize;
        int timestepOffset = t * units;
        int previousHiddenOffset = (t - 1) * units; // not read on the first timestep
        int hasPreviousHidden = t == 0 ? 0 : 1;

        clSetKernelArg(recurrentStepKernel, 0, sizeof(cl_mem), &inputBuffer);
        clSetKernelArg(recurrentStepKernel, 1, sizeof(cl_mem), &weightsBuffer);
        clSetKernelArg(recurrentStepKernel, 2, sizeof(cl_mem), &biasesBuffer);
        clSetKernelArg(recurrentStepKernel, 3, sizeof(cl_mem), &hiddenSequence);
        clSetKernelArg(recurrentStepKernel, 4, sizeof(cl_mem), &zSequence);
        clSetKernelArg(recurrentStepKernel, 5, sizeof(int), &featureSize);
        clSetKernelArg(recurrentStepKernel, 6, sizeof(int), &units);
        clSetKernelArg(recurrentStepKernel, 7, sizeof(int), &inputOffset);
        clSetKernelArg(recurrentStepKernel, 8, sizeof(int), &timestepOffset);
        clSetKernelArg(recurrentStepKernel, 9, sizeof(int), &previousHiddenOffset);
        clSetKernelArg(recurrentStepKernel, 10, sizeof(int), &hasPreviousHidden);

        clEnqueueNDRangeKernel(queue, recurrentStepKernel, 1, nullptr, &unitsWorkSize, nullptr, 0, nullptr, nullptr);

        ApplyRecurrentActivation(queue, activationKernel, activationFunction, zSequence, hiddenSequence, zStep, hiddenStep, timestepOffset, units);
    }

    clEnqueueReadBuffer(queue, zSequence, CL_FALSE, 0, sizeof(float) * sequenceStateSize, z_values.Data(), 0, nullptr, nullptr);
    clEnqueueReadBuffer(queue, hiddenSequence, CL_TRUE, 0, sizeof(float) * sequenceStateSize, activated_output.Data(), 0, nullptr, nullptr);

    Napi::Object output = Napi::Object::New(env);
    output.Set("activatedOutput", activated_output);
    output.Set("z_values", z_values);

    return output;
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

Napi::Value RecurrentBackward_GPU(const Napi::CallbackInfo& info) {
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
    String modelID = info[11].As<Napi::String>().Utf8Value();
    String layerID = info[12].As<Napi::String>().Utf8Value();

    int featureSize = weightShape[0];
    int units = weightShape[1];
    int inputWeightCount = featureSize * units;
    int inputDeltaSize = seqLen * featureSize;

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();

    cl_kernel derivativeKernel = gpu.kernel("d" + activationType);
    cl_kernel recurrentDeltaKernel = gpu.kernel("recurrent_delta");
    cl_kernel inputGradientKernel = gpu.kernel("recurrent_input_gradient");
    cl_kernel hiddenGradientKernel = gpu.kernel("recurrent_hidden_gradient");

    Napi::Float32Array inputDelta = Napi::Float32Array::New(env, inputDeltaSize);

    cl_mem inputBuffer = gpu.getInput(modelID, layerID);
    cl_mem weightsBuffer = gpu.getWeights(modelID, layerID);
    cl_mem weightGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_weight_grads", weightGrads_array.ElementLength());
    cl_mem biasGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_bias_grads", biasGrads_array.ElementLength());
    cl_mem zSequence = gpu.getZ(modelID, layerID);
    cl_mem hiddenSequence = gpu.getActivationOutput(modelID, layerID);
    cl_mem zStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_z_step", units);
    cl_mem derivativeStep = gpu.getOrCreate_DAct(modelID, layerID, units);
    cl_mem deltaStep = gpu.getOrCreate_Delta(modelID, layerID, units);
    cl_mem futureDelta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_future_delta", units);
    cl_mem incomingDelta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_incoming_delta", deltaArray.ElementLength());
    cl_mem inputDeltaBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_recurrent_input_delta", inputDeltaSize);

    EnqueueWrite(queue, incomingDelta, deltaArray.Data(), deltaArray.ElementLength());
    
    // dL/dh of the last timestep starts at zero
    const float zero = 0.0f;
    clEnqueueFillBuffer(queue, futureDelta, &zero, sizeof(float), 0, sizeof(float) * units, 0, nullptr, nullptr);

    size_t unitsWorkSize = static_cast<size_t>(units);
    size_t featureWorkSize = static_cast<size_t>(featureSize);
    int recurrentWeightOffset = inputWeightCount;

    std::vector<float> hostProbabilities(units);
    std::vector<float> hostDeltaVector(units);

    // backpropagation through time, newest timestep first
    #pragma omp parallel for
    for (int t = seqLen - 1; t >= 0; t--) {
        int timestepOffset = t * units;
        bool hasDirectDelta = returnSequence || t == seqLen - 1;
        int upperDeltaOffset = returnSequence ? timestepOffset : 0;
        int hasUpperDelta = hasDirectDelta ? 1 : 0;
        int deltaIncludesDerivative = (deltaAlreadyIncludesActivationDerivative && hasDirectDelta) ? 1 : 0;
        const float* upperDelta = hasDirectDelta ? deltaArray.Data() + upperDeltaOffset : nullptr;

        if (activationType == "softmax") {
            // Softmax couples every unit, so compute this timestep's derivative on the host.
            clEnqueueReadBuffer(queue, hiddenSequence, CL_FALSE, sizeof(float) * timestepOffset, sizeof(float) * units, hostProbabilities.data(), 0, nullptr, nullptr);
            clEnqueueReadBuffer(queue, futureDelta, CL_TRUE, 0, sizeof(float) * units, hostDeltaVector.data(), 0, nullptr, nullptr);

            if (!deltaIncludesDerivative) {
                for (int j = 0; j < units; j++) {
                    hostDeltaVector[j] += upperDelta ? upperDelta[j] : 0.0f;
                }
            }

            float dotProduct = 0.0f;
            for (int j = 0; j < units; j++) dotProduct += hostProbabilities[j] * hostDeltaVector[j];

            for (int j = 0; j < units; j++) {
                float softmaxDelta = hostProbabilities[j] * (hostDeltaVector[j] - dotProduct);
                if (deltaIncludesDerivative && upperDelta) {
                    softmaxDelta += upperDelta[j];
                }
                hostDeltaVector[j] = softmaxDelta;
            }
            clEnqueueWriteBuffer(queue, deltaStep, CL_FALSE, 0, sizeof(float) * units, hostDeltaVector.data(), 0, nullptr, nullptr);
        } else {
            // element-wise activation derivative of this timestep
            clEnqueueCopyBuffer(queue, zSequence, zStep, sizeof(float) * timestepOffset, 0, sizeof(float) * units, 0, nullptr, nullptr);

            clSetKernelArg(derivativeKernel, 0, sizeof(cl_mem), &zStep);
            clSetKernelArg(derivativeKernel, 1, sizeof(cl_mem), &derivativeStep);
            clSetKernelArg(derivativeKernel, 2, sizeof(int), &units);
            clEnqueueNDRangeKernel(queue, derivativeKernel, 1, nullptr, &unitsWorkSize, nullptr, 0, nullptr, nullptr);

            clSetKernelArg(recurrentDeltaKernel, 0, sizeof(cl_mem), &derivativeStep);
            clSetKernelArg(recurrentDeltaKernel, 1, sizeof(cl_mem), &incomingDelta);
            clSetKernelArg(recurrentDeltaKernel, 2, sizeof(cl_mem), &futureDelta);
            clSetKernelArg(recurrentDeltaKernel, 3, sizeof(cl_mem), &deltaStep);
            clSetKernelArg(recurrentDeltaKernel, 4, sizeof(int), &units);
            clSetKernelArg(recurrentDeltaKernel, 5, sizeof(int), &hasUpperDelta);
            clSetKernelArg(recurrentDeltaKernel, 6, sizeof(int), &deltaIncludesDerivative);
            clSetKernelArg(recurrentDeltaKernel, 7, sizeof(int), &upperDeltaOffset);
            clEnqueueNDRangeKernel(queue, recurrentDeltaKernel, 1, nullptr, &unitsWorkSize, nullptr, 0, nullptr, nullptr);
        }

        // gradient with respect to the layer input and the input weight gradients
        int inputOffset = t * featureSize;

        clSetKernelArg(inputGradientKernel, 0, sizeof(cl_mem), &deltaStep);
        clSetKernelArg(inputGradientKernel, 1, sizeof(cl_mem), &weightsBuffer);
        clSetKernelArg(inputGradientKernel, 2, sizeof(cl_mem), &inputBuffer);
        clSetKernelArg(inputGradientKernel, 3, sizeof(cl_mem), &weightGradsBuffer);
        clSetKernelArg(inputGradientKernel, 4, sizeof(cl_mem), &inputDeltaBuffer);
        clSetKernelArg(inputGradientKernel, 5, sizeof(int), &featureSize);
        clSetKernelArg(inputGradientKernel, 6, sizeof(int), &units);
        clSetKernelArg(inputGradientKernel, 7, sizeof(int), &inputOffset);

        clEnqueueNDRangeKernel(queue, inputGradientKernel, 1, nullptr, &featureWorkSize, nullptr, 0, nullptr, nullptr);

        // recurrent weight gradients, bias gradients and dL/dh for the previous timestep
        int previousHiddenOffset = (t - 1) * units;
        int hasPreviousHidden = t == 0 ? 0 : 1;

        clSetKernelArg(hiddenGradientKernel, 0, sizeof(cl_mem), &deltaStep);
        clSetKernelArg(hiddenGradientKernel, 1, sizeof(cl_mem), &weightsBuffer);
        clSetKernelArg(hiddenGradientKernel, 2, sizeof(cl_mem), &hiddenSequence);
        clSetKernelArg(hiddenGradientKernel, 3, sizeof(cl_mem), &weightGradsBuffer);
        clSetKernelArg(hiddenGradientKernel, 4, sizeof(cl_mem), &biasGradsBuffer);
        clSetKernelArg(hiddenGradientKernel, 5, sizeof(cl_mem), &futureDelta);
        clSetKernelArg(hiddenGradientKernel, 6, sizeof(int), &units);
        clSetKernelArg(hiddenGradientKernel, 7, sizeof(int), &recurrentWeightOffset);
        clSetKernelArg(hiddenGradientKernel, 8, sizeof(int), &previousHiddenOffset);
        clSetKernelArg(hiddenGradientKernel, 9, sizeof(int), &hasPreviousHidden);

        clEnqueueNDRangeKernel(queue, hiddenGradientKernel, 1, nullptr, &unitsWorkSize, nullptr, 0, nullptr, nullptr);
    }

    clEnqueueReadBuffer(queue, inputDeltaBuffer, CL_TRUE, 0, sizeof(float) * inputDeltaSize, inputDelta.Data(), 0, nullptr, nullptr);

    Napi::Object output = Napi::Object::New(env);
    output.Set("delta", inputDelta);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);

    return output;
}

Napi::Value RecurrentForward_wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return RecurrentForward_GPU(info);
    return RecurrentForward_CPU(info);
}

Napi::Value RecurrentBackward_wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return RecurrentBackward_GPU(info);
    return RecurrentBackward_CPU(info);
}

void recurrentFunc(const Napi::Env env, const Napi::Object exports) {
   exports.Set("recurrentForward", Napi::Function::New(env, RecurrentForward_wrapper));
   exports.Set("recurrentBackward", Napi::Function::New(env, RecurrentBackward_wrapper));
}