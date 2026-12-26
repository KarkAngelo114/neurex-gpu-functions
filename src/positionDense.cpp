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

static void RunBatchedPositionDenseMatMul(cl_command_queue queue, cl_kernel batchedMatMul, cl_mem inputSequence, cl_mem weights, cl_mem biases, cl_mem zSequence, int seqLen, int featureSize, int units) {
    clSetKernelArg(batchedMatMul, 0, sizeof(cl_mem), &inputSequence);
    clSetKernelArg(batchedMatMul, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(batchedMatMul, 2, sizeof(cl_mem), &biases);
    clSetKernelArg(batchedMatMul, 3, sizeof(cl_mem), &zSequence);
    clSetKernelArg(batchedMatMul, 4, sizeof(int), &seqLen);
    clSetKernelArg(batchedMatMul, 5, sizeof(int), &featureSize);
    clSetKernelArg(batchedMatMul, 6, sizeof(int), &units);

    size_t globalWorkSize[2] = {
        static_cast<size_t>(seqLen),
        static_cast<size_t>(units),
    };
    clEnqueueNDRangeKernel(queue, batchedMatMul, 2, nullptr, globalWorkSize, nullptr, 0, nullptr, nullptr);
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

/** Copies one timestep of `length` floats from a sequence buffer at `offset` into a step buffer. */
static void CopyPositionDenseStep(cl_command_queue queue, cl_mem sequence, cl_mem step, int offset, int length) {
    clEnqueueCopyBuffer(queue, sequence, step, sizeof(float) * offset, 0, sizeof(float) * length, 0, nullptr, nullptr);
}

/** Copies one timestep of `length` floats from a step buffer into a sequence buffer at `offset`. */
static void WritePositionDenseStep(cl_command_queue queue, cl_mem step, cl_mem sequence, int offset, int length) {
    clEnqueueCopyBuffer(queue, step, sequence, 0, sizeof(float) * offset, sizeof(float) * length, 0, nullptr, nullptr);
}

Napi::Value PositionDenseForward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array input_array = info[0].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[3].As<Napi::Array>());
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    String activation_type = info[5].As<Napi::String>().Utf8Value();
    bool returnSequence = info[6].IsUndefined() ? true : info[6].As<Napi::Boolean>().Value();
    String modelID = info[7].As<Napi::String>().Utf8Value();
    String layerID = info[8].As<Napi::String>().Utf8Value();

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel activationKernel = gpu.kernel(activation_type+"_op");
    cl_kernel batchedMatMul = gpu.kernel("batchedMatMul");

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
    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem biases = gpu.getBiases(modelID, layerID);
    cl_mem all_z_values = gpu.getOrCreate_Z(modelID, layerID, static_cast<size_t>(finalOutputSize));
    cl_mem all_activated_output = gpu.getOrCreate_ActivationOutput(modelID, layerID, static_cast<size_t>(finalOutputSize));
    clEnqueueWriteBuffer(queue, input_vector, CL_FALSE, 0, sizeof(float) * inputSize, input_array.Data(), 0, nullptr, nullptr);

    // resuable buffers
    cl_mem z_t = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_Z_t", static_cast<size_t>(units));
    cl_mem o_t = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_o_t", static_cast<size_t>(units));

    // One batched matmul replaces the host timestep loop and produces all z values.
    RunBatchedPositionDenseMatMul(queue, batchedMatMul, input_vector, weights, biases, all_z_values, seqLen, featureSize, units);

    if (activation_type == "softmax") {
        for (int t = 0; t < seqLen; t++) {
            const int outputOffset = t * units;
            CopyPositionDenseStep(queue, all_z_values, z_t, outputOffset, units);
            ApplyPositionDenseActivation(queue, activationKernel, activation_type, z_t, o_t, units);
            WritePositionDenseStep(queue, o_t, all_activated_output, outputOffset, units);
        }
    }
    else {
        clSetKernelArg(activationKernel, 0, sizeof(cl_mem), &all_z_values);
        clSetKernelArg(activationKernel, 1, sizeof(cl_mem), &all_activated_output);
        clSetKernelArg(activationKernel, 2, sizeof(int), &finalOutputSize);
        size_t globalWorkSize = static_cast<size_t>(finalOutputSize);
        clEnqueueNDRangeKernel(queue, activationKernel, 1, nullptr, &globalWorkSize, nullptr, 0, nullptr, nullptr);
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
    bool returnSequence = info[6].IsUndefined() ? true : info[6].As<Napi::Boolean>().Value();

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

    // info[0] (layer input), info[1] (layer output) and info[2] (z_values) are cached on the GPU by the forward pass
    Float32Array delta = info[3].As<Napi::Float32Array>();
    Float32Array weightGrads_array = info[5].As<Napi::Float32Array>();
    Float32Array biasGrads_array = info[6].As<Napi::Float32Array>();
    IntArray weightShape = Vectorize(info[7].As<Napi::Array>());
    int seqLen = info[8].As<Napi::Number>().Int32Value();
    String activation_type = info[9].As<Napi::String>().Utf8Value();
    bool deltaAlreadyIncludesActivationDerivative = info[10].As<Napi::Boolean>().Value();
    bool returnSequence = info[11].IsUndefined() ? true : info[11].As<Napi::Boolean>().Value();
    String modelID = info[12].As<Napi::String>().Utf8Value();
    String layerID = info[13].As<Napi::String>().Utf8Value();

    int featureSize = weightShape[0];
    int units = weightShape[1];
    int sequenceOutputSize = units * seqLen;
    int finalDeltaSize = featureSize * seqLen;
    // The incoming delta has the full sequence length unless only the last timestep was returned.
    int incomingDeltaSize = returnSequence ? sequenceOutputSize : units;

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel deltaMatmulKernel = gpu.kernel("batchedDeltaMatMul");
    cl_kernel derivativeKernel = gpu.kernel("d" + activation_type);
    cl_kernel elementWiseKernel = gpu.kernel("element_wise_mul");
    cl_kernel gradientKernel = gpu.kernel("accumulateWeightsAndBiasGradsDenseBatched");
    cl_kernel softmaxDotKernel = gpu.kernel("batchedSoftmaxDot");
    cl_kernel softmaxDerivativeKernel = gpu.kernel("batchedDSoftmax");

    // values cached by the forward pass, so nothing is uploaded again
    cl_mem inputSequence = gpu.getInput(modelID, layerID);
    cl_mem zSequence = gpu.getZ(modelID, layerID);
    cl_mem outputSequence = gpu.getActivationOutput(modelID, layerID);
    cl_mem weights = gpu.getWeights(modelID, layerID);

    // sequence-sized buffers for the whole backward pass, keyed the same way the optimizer reads the gradients
    cl_mem incomingDelta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_incoming_delta", static_cast<size_t>(sequenceOutputSize));
    cl_mem derivativeSequence = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_derivative", static_cast<size_t>(sequenceOutputSize));
    cl_mem activationDelta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_activation_delta", static_cast<size_t>(sequenceOutputSize));
    cl_mem softmaxDots = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_softmax_dots", static_cast<size_t>(seqLen));
    cl_mem finalDeltaBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_positional_dense_final_delta", static_cast<size_t>(finalDeltaSize));
    cl_mem weightGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_weight_grads", weightGrads_array.ElementLength());
    cl_mem biasGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_bias_grads", biasGrads_array.ElementLength());

    Napi::Float32Array finalDelta = getOrCreateBuffer(env, modelID, layerID + "_positional_dense_backward_delta", finalDeltaSize);

    // Upload the incoming delta. When only the last timestep is returned, zero the
    // earlier rows and put the delta on the last row. The zero rows add no gradients,
    // so every batched kernel can process the whole sequence in one launch.
    if (returnSequence) {
        clEnqueueWriteBuffer(queue, incomingDelta, CL_FALSE, 0, sizeof(float) * incomingDeltaSize, delta.Data(), 0, nullptr, nullptr);
    } else {
        gpu.resetOpenCLBuffer(modelID, layerID + "_positional_dense_incoming_delta");
        const size_t lastRowOffset = sizeof(float) * (sequenceOutputSize - units);
        clEnqueueWriteBuffer(queue, incomingDelta, CL_FALSE, lastRowOffset, sizeof(float) * incomingDeltaSize, delta.Data(), 0, nullptr, nullptr);
    }

    const size_t totalOutputElements = static_cast<size_t>(sequenceOutputSize);

    if (deltaAlreadyIncludesActivationDerivative) {
        // the incoming delta is already the activation delta, so use it as-is
        clEnqueueCopyBuffer(queue, incomingDelta, activationDelta, 0, 0, sizeof(float) * sequenceOutputSize, 0, nullptr, nullptr);
    } else if (activation_type == "softmax") {
        // softmax couples all units, so one work item per timestep computes that timestep's dot product
        size_t dotWorkSize = static_cast<size_t>(seqLen);
        clSetKernelArg(softmaxDotKernel, 0, sizeof(cl_mem), &outputSequence);
        clSetKernelArg(softmaxDotKernel, 1, sizeof(cl_mem), &incomingDelta);
        clSetKernelArg(softmaxDotKernel, 2, sizeof(cl_mem), &softmaxDots);
        clSetKernelArg(softmaxDotKernel, 3, sizeof(int), &units);
        clEnqueueNDRangeKernel(queue, softmaxDotKernel, 1, nullptr, &dotWorkSize, nullptr, 0, nullptr, nullptr);

        size_t softmaxWorkSize[2] = {
            static_cast<size_t>(seqLen),
            static_cast<size_t>(units),
        };
        clSetKernelArg(softmaxDerivativeKernel, 0, sizeof(cl_mem), &outputSequence);
        clSetKernelArg(softmaxDerivativeKernel, 1, sizeof(cl_mem), &incomingDelta);
        clSetKernelArg(softmaxDerivativeKernel, 2, sizeof(cl_mem), &softmaxDots);
        clSetKernelArg(softmaxDerivativeKernel, 3, sizeof(cl_mem), &activationDelta);
        clSetKernelArg(softmaxDerivativeKernel, 4, sizeof(int), &units);
        clEnqueueNDRangeKernel(queue, softmaxDerivativeKernel, 2, nullptr, softmaxWorkSize, nullptr, 0, nullptr, nullptr);
    } else {
        // element-wise derivative over the whole sequence, then chain rule with the incoming delta
        clSetKernelArg(derivativeKernel, 0, sizeof(cl_mem), &zSequence);
        clSetKernelArg(derivativeKernel, 1, sizeof(cl_mem), &derivativeSequence);
        clSetKernelArg(derivativeKernel, 2, sizeof(int), &sequenceOutputSize);
        clEnqueueNDRangeKernel(queue, derivativeKernel, 1, nullptr, &totalOutputElements, nullptr, 0, nullptr, nullptr);

        clSetKernelArg(elementWiseKernel, 0, sizeof(cl_mem), &derivativeSequence);
        clSetKernelArg(elementWiseKernel, 1, sizeof(cl_mem), &incomingDelta);
        clSetKernelArg(elementWiseKernel, 2, sizeof(cl_mem), &activationDelta);
        clSetKernelArg(elementWiseKernel, 3, sizeof(int), &sequenceOutputSize);
        clEnqueueNDRangeKernel(queue, elementWiseKernel, 1, nullptr, &totalOutputElements, nullptr, 0, nullptr, nullptr);
    }

    // weight and bias gradients summed over every timestep in one launch
    size_t gradientWorkSize[2] = {
        static_cast<size_t>(featureSize),
        static_cast<size_t>(units),
    };
    clSetKernelArg(gradientKernel, 0, sizeof(cl_mem), &inputSequence);
    clSetKernelArg(gradientKernel, 1, sizeof(cl_mem), &activationDelta);
    clSetKernelArg(gradientKernel, 2, sizeof(cl_mem), &weightGrads);
    clSetKernelArg(gradientKernel, 3, sizeof(cl_mem), &biasGrads);
    clSetKernelArg(gradientKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(gradientKernel, 5, sizeof(int), &featureSize);
    clSetKernelArg(gradientKernel, 6, sizeof(int), &units);
    clEnqueueNDRangeKernel(queue, gradientKernel, 2, nullptr, gradientWorkSize, nullptr, 0, nullptr, nullptr);

    // delta sent down to the previous layer for every timestep in one launch
    size_t deltaWorkSize[2] = {
        static_cast<size_t>(seqLen),
        static_cast<size_t>(featureSize),
    };
    clSetKernelArg(deltaMatmulKernel, 0, sizeof(cl_mem), &activationDelta);
    clSetKernelArg(deltaMatmulKernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(deltaMatmulKernel, 2, sizeof(cl_mem), &finalDeltaBuffer);
    clSetKernelArg(deltaMatmulKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(deltaMatmulKernel, 4, sizeof(int), &featureSize);
    clSetKernelArg(deltaMatmulKernel, 5, sizeof(int), &units);
    clEnqueueNDRangeKernel(queue, deltaMatmulKernel, 2, nullptr, deltaWorkSize, nullptr, 0, nullptr, nullptr);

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
    bool returnSequence = info[11].IsUndefined() ? true : info[11].As<Napi::Boolean>().Value();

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