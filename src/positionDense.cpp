#include <napi.h>
#include <unordered_map>
#include "global_activations/global_activations.h"
#include <omp.h>
#include <CL/cl.h>
#include <vector>
#include "functions/functions.h"
#include "globals/globals.h"
#include "gpu/gpu_context.h"
#include "math-modules/exports.h"
#include <algorithm>
#include <cmath>
#include <limits>
using IntArray = std::vector<int>;
using Float32Array = Napi::Float32Array;
using String = std::string;
using Object = Napi::Object;
using ACTIVATION_MAP = std::unordered_map<std::string, void(*)(Napi::Float32Array& referenceDataBuffer, Napi::Float32Array& bufferToWriteOn)>; 

static IntArray Vectorize(const Napi::Array& arr) {
    IntArray VectorArray;
    VectorArray.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); i++) {
        VectorArray.push_back(arr.Get(i).As<Napi::Number>().Int32Value());
    }
    return VectorArray;
}

static void AccumulateGradient(float* layerInput, float* deltaZ, float* weightGrads, float* biasGrads, int inputSize, int outputSize) {
    // `deltaZ` is the activation delta of the current timestep. Weights and biases are shared across timesteps,
    // so every timestep accumulates into the same gradient buffers.
    
    #pragma omp parallel for
    for (int i = 0; i < outputSize; i++) {
        biasGrads[i] += deltaZ[i];
    }

    for (int i = 0; i < inputSize; i++) {
        float inputVal = layerInput[i];
        int rowStart = i * outputSize;

        #pragma omp unroll partial(4)
        for (int j = 0; j < outputSize; j++) {
            weightGrads[rowStart + j] += inputVal * deltaZ[j];
        }
    }
}

static void RunPositionDenseMatMul(cl_command_queue queue, cl_kernel matmul, cl_mem inputSequence, cl_mem inputStep, cl_mem weights, cl_mem biases, cl_mem zStep, int inputOffset, int featureSize, int units) {
    clEnqueueCopyBuffer(queue, inputSequence, inputStep, sizeof(float) * inputOffset, 0, sizeof(float) * featureSize, 0, nullptr, nullptr);

    clSetKernelArg(matmul, 0, sizeof(cl_mem), &inputStep);
    clSetKernelArg(matmul, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(matmul, 2, sizeof(cl_mem), &biases);
    clSetKernelArg(matmul, 3, sizeof(cl_mem), &zStep);
    clSetKernelArg(matmul, 4, sizeof(int), &featureSize);
    clSetKernelArg(matmul, 5, sizeof(int), &units);

    size_t globalWorkSize = static_cast<size_t>(units);
    clEnqueueNDRangeKernel(queue, matmul, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);
}

static void ApplyPositionDenseActivation(cl_command_queue queue, cl_kernel activationKernel, const String& activationType, cl_mem zStep, cl_mem outputStep, int units) {
    if (activationType == "softmax") {
        std::vector<float> zValues(units);
        clEnqueueReadBuffer(queue, zStep, CL_TRUE, 0, sizeof(float) * units, zValues.data(), 0, nullptr, nullptr);

        float maxValue = zValues[0];
        for (int i = 1; i < units; i++) {
            maxValue = std::max(maxValue, zValues[i]);
        }

        float sum = 0.0f;
        for (int i = 0; i < units; i++) {
            sum += std::exp(zValues[i] - maxValue);
        }

        clSetKernelArg(activationKernel, 0, sizeof(cl_mem), &zStep);
        clSetKernelArg(activationKernel, 1, sizeof(cl_mem), &outputStep);
        clSetKernelArg(activationKernel, 2, sizeof(float), &maxValue);
        clSetKernelArg(activationKernel, 3, sizeof(float), &sum);
        clSetKernelArg(activationKernel, 4, sizeof(int), &units);
    }
    else {
        clSetKernelArg(activationKernel, 0, sizeof(cl_mem), &zStep);
        clSetKernelArg(activationKernel, 1, sizeof(cl_mem), &outputStep);
        clSetKernelArg(activationKernel, 2, sizeof(int), &units);
    }

    size_t globalWorkSize = static_cast<size_t>(units);
    clEnqueueNDRangeKernel(queue, activationKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);
}

static void CopyPositionDenseStepToSequence(cl_command_queue queue, cl_mem zStep, cl_mem outputStep, cl_mem zSequence, cl_mem outputSequence, int outputOffset, int units ) {
    const size_t stepBytes = sizeof(float) * units;
    const size_t sequenceOffset = sizeof(float) * outputOffset;
    clEnqueueCopyBuffer(queue, zStep, zSequence, 0, sequenceOffset, stepBytes, 0, nullptr, nullptr);
    clEnqueueCopyBuffer(queue, outputStep, outputSequence, 0, sequenceOffset, stepBytes, 0, nullptr, nullptr);
}

/** Copies one timestep of `length` floats from a sequence buffer at `offset` into a step buffer. */
static void CopyPositionDenseStep(cl_command_queue queue, cl_mem sequence, cl_mem step, int offset, int length) {
    clEnqueueCopyBuffer(queue, sequence, step, sizeof(float) * offset, 0, sizeof(float) * length, 0, nullptr, nullptr);
}

/** Copies one timestep of `length` floats from a step buffer into a sequence buffer at `offset`. */
static void WritePositionDenseStep(cl_command_queue queue, cl_mem step, cl_mem sequence, int offset, int length) {
    clEnqueueCopyBuffer(queue, step, sequence, 0, sizeof(float) * offset, sizeof(float) * length, 0, nullptr, nullptr);
}

/**
 * Computes the activation delta of one timestep (incoming delta passed through the activation derivative).
 * softmax couples all units, so its dot product is reduced on the host and passed in.
 * Every other activation runs its derivative kernel first, then an element-wise multiply with the incoming delta.
 */
static void ApplyPositionDenseActivationDelta( cl_command_queue queue, cl_kernel derivativeKernel, cl_kernel elementWiseKernel, cl_kernel softmaxDerivativeKernel, const String& activationType, cl_mem zStep, cl_mem outputStep, cl_mem incomingDeltaStep, cl_mem derivativeStep, cl_mem activationDeltaStep, float softmaxDotProduct, int units) {
    size_t globalWorkSize = static_cast<size_t>(units);

    if (activationType == "softmax") {
        clSetKernelArg(softmaxDerivativeKernel, 0, sizeof(cl_mem), &outputStep); // activated output = probabilities
        clSetKernelArg(softmaxDerivativeKernel, 1, sizeof(cl_mem), &incomingDeltaStep);
        clSetKernelArg(softmaxDerivativeKernel, 2, sizeof(cl_mem), &activationDeltaStep);
        clSetKernelArg(softmaxDerivativeKernel, 3, sizeof(float), &softmaxDotProduct);
        clSetKernelArg(softmaxDerivativeKernel, 4, sizeof(int), &units);

        clEnqueueNDRangeKernel(queue, softmaxDerivativeKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);
        return;
    }

    // element-wise derivative of the pre-activation values
    clSetKernelArg(derivativeKernel, 0, sizeof(cl_mem), &zStep);
    clSetKernelArg(derivativeKernel, 1, sizeof(cl_mem), &derivativeStep);
    clSetKernelArg(derivativeKernel, 2, sizeof(int), &units);

    clEnqueueNDRangeKernel(queue, derivativeKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);

    // chain rule: derivative * incoming delta
    clSetKernelArg(elementWiseKernel, 0, sizeof(cl_mem), &derivativeStep);
    clSetKernelArg(elementWiseKernel, 1, sizeof(cl_mem), &incomingDeltaStep);
    clSetKernelArg(elementWiseKernel, 2, sizeof(cl_mem), &activationDeltaStep);
    clSetKernelArg(elementWiseKernel, 3, sizeof(int), &units);

    clEnqueueNDRangeKernel(queue, elementWiseKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);
}

/** Adds one timestep's weight and bias gradients into the layer's shared gradient buffers. */
static void AccumulatePositionDenseGradients(cl_command_queue queue, cl_kernel gradientKernel, cl_mem inputStep, cl_mem activationDeltaStep, cl_mem weightGrads, cl_mem biasGrads, int featureSize, int units) {
    clSetKernelArg(gradientKernel, 0, sizeof(cl_mem), &inputStep);
    clSetKernelArg(gradientKernel, 1, sizeof(cl_mem), &activationDeltaStep);
    clSetKernelArg(gradientKernel, 2, sizeof(cl_mem), &weightGrads);
    clSetKernelArg(gradientKernel, 3, sizeof(cl_mem), &biasGrads);
    clSetKernelArg(gradientKernel, 4, sizeof(int), &featureSize);
    clSetKernelArg(gradientKernel, 5, sizeof(int), &units);

    size_t matrixSize[2] = {
        static_cast<size_t>(featureSize),
        static_cast<size_t>(units),
    };

    clEnqueueNDRangeKernel(queue, gradientKernel, 2, nullptr, matrixSize, nullptr, 0, nullptr, nullptr);
}

/** Projects one timestep's activation delta through the weights and stores it in the final delta sequence. */
static void ProjectPositionDenseDelta(cl_command_queue queue, cl_kernel deltaMatmulKernel, cl_mem activationDeltaStep, cl_mem weights, cl_mem projectedDeltaStep, cl_mem finalDelta, int inputOffset, int featureSize, int units) {
    clSetKernelArg(deltaMatmulKernel, 0, sizeof(cl_mem), &activationDeltaStep);
    clSetKernelArg(deltaMatmulKernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(deltaMatmulKernel, 2, sizeof(cl_mem), &projectedDeltaStep);
    clSetKernelArg(deltaMatmulKernel, 3, sizeof(int), &featureSize);
    clSetKernelArg(deltaMatmulKernel, 4, sizeof(int), &units);

    size_t globalWorkSize = static_cast<size_t>(featureSize);
    clEnqueueNDRangeKernel(queue, deltaMatmulKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);

    // delta_matmul writes from index 0, so move the timestep to its place in the sequence
    WritePositionDenseStep(queue, projectedDeltaStep, finalDelta, inputOffset, featureSize);
}

Napi::Value PositionDenseForward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array input_array = info[0].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[3].As<Napi::Array>());
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    String activation_type = info[5].As<Napi::String>().Utf8Value();
    String modelID = info[6].As<Napi::String>().Utf8Value();
    String layerID = info[7].As<Napi::String>().Utf8Value();
    bool returnSequence = info[8].IsUndefined() ? true : info[8].As<Napi::Boolean>().Value();

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel activationKernel = gpu.kernel(activation_type+"_op");
    cl_kernel matmul = gpu.kernel("matmul");

    size_t inputElementCount = input_array.ElementLength();

    int inputSize = static_cast<int>(inputElementCount);
    int featureSize = weightShape[0];
    int units = weightShape[1];
    int finalOutputSize = units * seqLen;
    // Returned buffers only hold the last timestep when returnSequence is false.
    int returnedOutputSize = returnSequence ? finalOutputSize : units;


    Float32Array z_values = getOrCreateBuffer(env, modelID, layerID+"_positional_dense_z_values", returnedOutputSize);
    Float32Array activated_output = getOrCreateBuffer(env, modelID, layerID+"_positional_dense_activated_output", returnedOutputSize);

    cl_mem input_vector = gpu.getOrCreate_Input(modelID, layerID, static_cast<size_t>(inputSize));
    clEnqueueWriteBuffer(queue, input_vector, CL_FALSE, 0, sizeof(float) * inputSize, input_array.Data(), 0, nullptr, nullptr);
    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem biases = gpu.getBiases(modelID, layerID);
    cl_mem all_z_values = gpu.getOrCreate_Z(modelID, layerID, static_cast<size_t>(finalOutputSize));
    cl_mem all_activated_output = gpu.getOrCreate_ActivationOutput(modelID, layerID, static_cast<size_t>(finalOutputSize));

    // resuable buffers
    cl_mem z_t = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_Z_t", static_cast<size_t>(units));
    cl_mem o_t = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_o_t", static_cast<size_t>(units));
    cl_mem input_t = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_input_t", static_cast<size_t>(featureSize));

    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        const int inputOffset = t * featureSize;
        const int outputOffset = t * units;

        // run matmul to get `z_t`
        RunPositionDenseMatMul(queue, matmul, input_vector, input_t, weights, biases, z_t, inputOffset, featureSize, units);

        // run activation to get `o_t`
        ApplyPositionDenseActivation(queue, activationKernel, activation_type, z_t, o_t, units);

        // write `z_t` and `o_t` unto `all_z_values` and `all_activated_output`
        CopyPositionDenseStepToSequence(queue, z_t, o_t, all_z_values, all_activated_output, outputOffset, units);
    }

    // Internal GPU sequences always keep every timestep for backward. Read either all or just the last timestep.
    const size_t readOffset = returnSequence ? 0 : sizeof(float) * (finalOutputSize - units);
    clEnqueueReadBuffer(queue, all_z_values, CL_FALSE, readOffset, sizeof(float) * returnedOutputSize, z_values.Data(), 0, nullptr, nullptr);
    clEnqueueReadBuffer(queue, all_activated_output, CL_TRUE, readOffset, sizeof(float) * returnedOutputSize, activated_output.Data(), 0, nullptr, nullptr);

    Object output = Object::New(env);
    output.Set("activatedOutput", activated_output);
    output.Set("z_values", z_values);
    return output;
}

Napi::Value positionalDenseForward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array input_array = info[0].As<Napi::Float32Array>();
    Float32Array weights_array = info[1].As<Napi::Float32Array>();
    Float32Array biases_array = info[2].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[3].As<Napi::Array>());
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    String activation_type = info[5].As<Napi::String>().Utf8Value();
    bool returnSequence = info[8].IsUndefined() ? true : info[8].As<Napi::Boolean>().Value();

    ACTIVATION_MAP activations = {
        {"linear", LINEAR},
        {"relu", RELU},
        {"sigmoid", SIGMOID},
        {"tanh", TANH},
        {"softmax", SOFTMAX}
    };

    int featureSize = weightShape[0];
    int units = weightShape[1];

    float* weights = weights_array.Data();
    float* biases = biases_array.Data();

    // reusable buffers 
    Float32Array z_t = Float32Array::New(env, units);
    Float32Array o_t = Float32Array::New(env, units);

    // final buffers hold the whole sequence or only the last timestep
    int returnedOutputSize = returnSequence ? seqLen * units : units;
    Float32Array activatedOutput = Float32Array::New(env, returnedOutputSize);
    Float32Array z_values = Float32Array::New(env, returnedOutputSize);

    // positional dense process input feature per timestep unlike classic dense that takes the whole input vector and projects them to weight matrix
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        int start_offset = t * featureSize;
        int output_offset = returnSequence ? t * units : (t == seqLen - 1 ? 0 : -1);
        
        float* input = subarray(env, input_array, start_offset, start_offset + featureSize).Data();

        // perform a matmul to input feature per timestep
        MatMul(input, weights, biases, z_t.Data(), featureSize, units);

        // run activation output
        activations[activation_type](z_t, o_t);

        // when returnSequence is false, only the last timestep is kept
        if (output_offset >= 0) {
            writeToBuffer(env, z_t, z_values, output_offset);
            writeToBuffer(env, o_t, activatedOutput, output_offset);
        }

    }

    Object output = Object::New(env);
    output.Set("activatedOutput", activatedOutput);
    output.Set("z_values", z_values);

    return output;

}

Napi::Value PositionDenseBackward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    // info[0] (layer input) and info[2] (z_values) are cached on the GPU by the forward pass
    Float32Array layerOutput_array = info[1].As<Napi::Float32Array>();
    Float32Array delta = info[3].As<Napi::Float32Array>();
    Float32Array weightGrads_array = info[5].As<Napi::Float32Array>();
    Float32Array biasGrads_array = info[6].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[7].As<Napi::Array>());
    int seqLen = info[8].As<Napi::Number>().Int32Value();
    String activation_type = info[9].As<Napi::String>().Utf8Value();
    bool deltaAlreadyIncludesActivationDerivative = info[10].As<Napi::Boolean>().Value();
    String modelID = info[11].As<Napi::String>().Utf8Value();
    String layerID = info[12].As<Napi::String>().Utf8Value();
    bool returnSequence = info[13].IsUndefined() ? true : info[13].As<Napi::Boolean>().Value();

    int featureSize = weightShape[0];
    int units = weightShape[1];
    int finalDeltaSize = featureSize * seqLen;
    // The incoming delta has the full sequence length unless only the last timestep was returned.
    int sequenceStateSize = returnSequence ? units * seqLen : units;

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel deltaMatmulKernel = gpu.kernel("delta_matmul");
    cl_kernel derivativeKernel = gpu.kernel("d" + activation_type);
    cl_kernel softmaxDerivativeKernel = gpu.kernel("dsoftmax");
    cl_kernel elementWiseKernel = gpu.kernel("element_wise_mul");
    cl_kernel gradientKernel = gpu.kernel("accumulateWeightsAndBiasGradsDense");

    // values cached by the forward pass, so nothing is uploaded again
    cl_mem inputSequence = gpu.getInput(modelID, layerID);
    cl_mem zSequence = gpu.getZ(modelID, layerID);
    cl_mem outputSequence = gpu.getActivationOutput(modelID, layerID);
    cl_mem weights = gpu.getWeights(modelID, layerID);

    // reusable per-timestep buffers. `_Z_t`, `_o_t` and `_input_t` are the same buffers the forward pass uses.
    cl_mem zStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_Z_t", static_cast<size_t>(units));
    cl_mem oStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_o_t", static_cast<size_t>(units));
    cl_mem inputStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_input_t", static_cast<size_t>(featureSize));
    cl_mem incomingDeltaStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_delta_in_t", static_cast<size_t>(units));
    cl_mem derivativeStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_derivative_t", static_cast<size_t>(units));
    cl_mem activationDeltaStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_activation_delta_t", static_cast<size_t>(units));
    cl_mem projectedDeltaStep = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_projected_delta_t", static_cast<size_t>(featureSize));

    // reusable sequence-sized buffers, keyed the same way the optimizer reads the gradients
    cl_mem incomingDelta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_incoming_delta", static_cast<size_t>(sequenceStateSize));
    cl_mem finalDeltaBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_final_delta", static_cast<size_t>(finalDeltaSize));
    cl_mem weightGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_weight_grads", weightGrads_array.ElementLength());
    cl_mem biasGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_bias_grads", biasGrads_array.ElementLength());

    Napi::Float32Array finalDelta = getOrCreateBuffer(env, modelID, layerID + "_positional_dense_backward_delta", finalDeltaSize);

    // upload the incoming delta once, then read one timestep at a time
    clEnqueueWriteBuffer(queue, incomingDelta, CL_FALSE, 0, sizeof(float) * sequenceStateSize, delta.Data(), 0, nullptr, nullptr);

    const float* probabilities = layerOutput_array.Data();
    const float* incomingDeltas = delta.Data();

    // When only the last timestep is returned, only that timestep gets an upstream gradient.
    const int steps = returnSequence ? seqLen : 1;
    #pragma omp parallel for
    for (int step = 0; step < steps; step++) {
        const int t = returnSequence ? step : seqLen - 1;
        const int inputOffset = t * featureSize;
        // GPU cached z/output sequences always hold every timestep.
        const int outputOffset = t * units;
        // Incoming delta and layerOutput are trimmed to the last timestep when returnSequence is false.
        const int deltaOffset = returnSequence ? outputOffset : 0;

        CopyPositionDenseStep(queue, incomingDelta, incomingDeltaStep, deltaOffset, units);
        CopyPositionDenseStep(queue, inputSequence, inputStep, inputOffset, featureSize);

        if (deltaAlreadyIncludesActivationDerivative) {
            // the incoming delta is already the activation delta, so use it as-is
            clEnqueueCopyBuffer(queue, incomingDeltaStep, activationDeltaStep, 0, 0, sizeof(float) * units, 0, nullptr, nullptr);
        } else if (activation_type == "softmax") {
            // softmax couples all units, so its dot product is reduced on the host
            const float* timestepProbabilities = probabilities + deltaOffset;
            const float* timestepDelta = incomingDeltas + deltaOffset;

            float dotProduct = 0.0f;
            for (int j = 0; j < units; j++) {
                dotProduct += timestepProbabilities[j] * timestepDelta[j];
            }

            CopyPositionDenseStep(queue, outputSequence, oStep, outputOffset, units);

            ApplyPositionDenseActivationDelta(queue, derivativeKernel, elementWiseKernel, softmaxDerivativeKernel, activation_type, zStep, oStep, incomingDeltaStep, derivativeStep, activationDeltaStep, dotProduct, units);
        } else {
            CopyPositionDenseStep(queue, zSequence, zStep, outputOffset, units);

            ApplyPositionDenseActivationDelta(queue, derivativeKernel, elementWiseKernel, softmaxDerivativeKernel, activation_type, zStep, oStep, incomingDeltaStep, derivativeStep, activationDeltaStep, 0.0f, units);
        }

        // weight and bias gradients use the layer input and the activation delta of this timestep
        AccumulatePositionDenseGradients(queue, gradientKernel, inputStep, activationDeltaStep, weightGrads, biasGrads, featureSize, units);

        // delta sent down to the previous layer
        ProjectPositionDenseDelta(queue, deltaMatmulKernel, activationDeltaStep, weights, projectedDeltaStep, finalDeltaBuffer, inputOffset, featureSize, units);
    }

    clEnqueueReadBuffer(queue, finalDeltaBuffer, CL_TRUE, 0, sizeof(float) * finalDeltaSize, finalDelta.Data(), 0, nullptr, nullptr);

    Object output = Object::New(env);
    output.Set("delta", finalDelta);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);

    return output;
}

Napi::Value positionalDenseBackward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array layerInput_array = info[0].As<Napi::Float32Array>();
    Float32Array layerOutput_array = info[1].As<Napi::Float32Array>();
    Float32Array z_values = info[2].As<Napi::Float32Array>();
    Float32Array delta = info[3].As<Napi::Float32Array>();
    Float32Array weights_array = info[4].As<Napi::Float32Array>();
    Float32Array weightGrads_array = info[5].As<Napi::Float32Array>();
    Float32Array biasGrads_array = info[6].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[7].As<Napi::Array>());
    int seqLen = info[8].As<Napi::Number>().Int32Value();
    String activation_type = info[9].As<Napi::String>().Utf8Value();
    bool deltaAlreadyIncludesActivationDerivative = info[10].As<Napi::Boolean>().Value();
    bool returnSequence = info[13].IsUndefined() ? true : info[13].As<Napi::Boolean>().Value();


    int featureSize = weightShape[0];
    int units = weightShape[1];

    ACTIVATION_MAP derivativeActivations = {
        {"linear", DLINEAR},
        {"relu", DRELU},
        {"sigmoid", DSIGMOID},
        {"tanh", DTANH}
    };

    // reusable buffers
    Float32Array d_t = Float32Array::New(env, featureSize);
    Float32Array d_partial = Float32Array::New(env, units);
    Float32Array element_wise_res = Float32Array::New(env, units);

    Float32Array finalDelta = Float32Array::New(env, featureSize * seqLen);

    // When only the last timestep is returned, cached z/output/delta have length `units`.
    const int steps = returnSequence ? seqLen : 1;
    #pragma omp parallel for
    for (int step = 0; step < steps; step++) {
        int t = returnSequence ? step : seqLen - 1;
        int o_offset = returnSequence ? t * units : 0;
        int i_offset = t * featureSize;

        // this is for running a derivative activation. DSoftmax needs 2 arrays which are the incoming delta layer's activated output
        // these three buffers has the size of units
        Float32Array input_delta = subarray(env, delta, o_offset, o_offset + units);
        Float32Array zs = subarray(env, z_values, o_offset, o_offset + units);
        Float32Array layerOutput = subarray(env, layerOutput_array, o_offset, o_offset + units);

        // this is for calculating the gradients.
        float* layerInput = subarray(env, layerInput_array, i_offset, i_offset + featureSize).Data();

        if (!deltaAlreadyIncludesActivationDerivative) {
            if (activation_type == "softmax") {
                DSOFTMAX(layerOutput, input_delta, element_wise_res); // take the layer output and incoming delta, write output to element_wise_res
            }
            else {
                derivativeActivations[activation_type](zs, d_partial); // get the derivative of zs
                ElementWiseMul(d_partial.Data(), input_delta.Data(), element_wise_res.Data(), units); // perform element_wise_mul
            }
        }
        else {
            // the incoming delta already went through the activation derivative, so use it as-is
            writeToBuffer(env, input_delta, element_wise_res, 0);
        }

        // the gradients use the activation delta (element_wise_res), not the projected delta below
        AccumulateGradient(layerInput, element_wise_res.Data(), weightGrads_array.Data(), biasGrads_array.Data(), featureSize, units);

        // perform transposeMatMul with `element_wise_res` and weights to get the projected delta (d_t)
        TransposedMatMul(element_wise_res.Data(), weights_array.Data(), d_t.Data(), featureSize, units);

        // write `d_t` to `finalDelta` buffer
        writeToBuffer(env, d_t, finalDelta, i_offset);
    }

    Object output = Object::New(env);
    output.Set("delta", finalDelta);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);

    return output;
}

Napi::Value positionalDenseForward_wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return PositionDenseForward_GPU(info);
    return positionalDenseForward_CPU(info);
}

Napi::Value positionalDenseBackward_wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return PositionDenseBackward_GPU(info);
    return positionalDenseBackward_CPU(info);
}

void positional_dense(Napi::Env env, Napi::Object exports) {
    exports.Set("positionalDenseForward", Napi::Function::New(env, positionalDenseForward_wrapper));
    exports.Set("positionalDenseBackward", Napi::Function::New(env, positionalDenseBackward_wrapper));
}