#include <napi.h>
#include <omp.h>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include "math-modules/exports.h"
#include "global_activations/global_activations.h"
#include "gpu/gpu_context.h"
#include "globals/globals.h"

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

Napi::Value CoreSimpleAttention_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    int embedDim = info[3].As<Napi::Number>().Int32Value();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    float dkRoot = info[5].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[6].As<Napi::Boolean>().Value();
    String modelID = info[7].As<Napi::String>().Utf8Value();
    String layerID = info[8].As<Napi::String>().Utf8Value();

    auto& gpu = GpuContext::instance();
    cl_context context = gpu.context();
    cl_command_queue queue = gpu.queue();
    cl_kernel projectToQKV_kernel = gpu.kernel("projectQKV");
    cl_kernel transposed_kernel = gpu.kernel("transpose2D");
    cl_kernel scale_dot_product_kernel = gpu.kernel("scaleDotProduct");
    cl_kernel softmaxKernel = gpu.kernel("applySoftmax");
    cl_kernel finalDotProduct = gpu.kernel("batchedDotProduct");

    cl_device_id device = nullptr;
    cl_int status = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);

    size_t deviceMaxWorkGroup = 0;
    size_t kernelMaxWorkGroup = 0;

    if (status == CL_SUCCESS) {
        status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(deviceMaxWorkGroup), &deviceMaxWorkGroup, nullptr);
    }

    if (status == CL_SUCCESS) {
        status = clGetKernelWorkGroupInfo(softmaxKernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernelMaxWorkGroup), &kernelMaxWorkGroup, nullptr);
    }

    if (status != CL_SUCCESS) {
        Napi::Error::New(env, "Failed to query OpenCL work-group limits").ThrowAsJavaScriptException();
        return env.Null();
    }

    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem biases = gpu.getBiases(modelID, layerID);

    int size = seqLen * embedDim;
    int S_size = seqLen * seqLen;

    Float32Array output = getOrCreateBuffer(env, modelID, layerID, size);

    // cacheable buffers (can be used for backprop, or used in this function)
    cl_mem Q = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_simple_attnetion_Q", static_cast<size_t>(size));
    cl_mem K = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_simple_attnetion_K", static_cast<size_t>(size));
    cl_mem V = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_simple_attnetion_V", static_cast<size_t>(size));
    cl_mem transposed_K = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_simple_attnetion_K_transposed", static_cast<size_t>(size));
    cl_mem outputBuffer = gpu.getOrCreate_ActivationOutput(modelID, layerID+"_simple_attnetion_output", static_cast<size_t>(size));
    cl_mem S =  gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_simple_attnetion_S", static_cast<size_t>(S_size));
    cl_mem input = gpu.getOrCreate_Input(modelID, layerID, static_cast<size_t>(size)); // cache input for gradient accumulation
    clEnqueueWriteBuffer(queue, input, CL_FALSE, 0, sizeof(float) * size, inputTensor.Data(), 0, nullptr, nullptr);

    // project to QKV
    clSetKernelArg(projectToQKV_kernel, 0, sizeof(cl_mem), &input);
    clSetKernelArg(projectToQKV_kernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(projectToQKV_kernel, 2, sizeof(cl_mem), &biases);
    clSetKernelArg(projectToQKV_kernel, 3, sizeof(cl_mem), &Q);
    clSetKernelArg(projectToQKV_kernel, 4, sizeof(cl_mem), &K);
    clSetKernelArg(projectToQKV_kernel, 5, sizeof(cl_mem), &V);
    clSetKernelArg(projectToQKV_kernel, 6, sizeof(int), &seqLen);
    clSetKernelArg(projectToQKV_kernel, 7, sizeof(int), &embedDim);

    size_t global_size[2] = {
        (size_t)seqLen,
        (size_t)embedDim
    };

    clEnqueueNDRangeKernel(queue, projectToQKV_kernel, 2, nullptr, global_size, nullptr, 0, nullptr, nullptr);

    // tranpose K
    clSetKernelArg(transposed_kernel, 0, sizeof(cl_mem), &K);
    clSetKernelArg(transposed_kernel, 1, sizeof(cl_mem), &transposed_K);
    clSetKernelArg(transposed_kernel, 2, sizeof(int), &seqLen);
    clSetKernelArg(transposed_kernel, 3, sizeof(int), &embedDim);

    clEnqueueNDRangeKernel(queue, transposed_kernel, 2, nullptr, global_size, nullptr, 0, nullptr, nullptr);

    // run scale-dot-product
    clSetKernelArg(scale_dot_product_kernel, 0, sizeof(cl_mem), &Q);
    clSetKernelArg(scale_dot_product_kernel, 1, sizeof(cl_mem), &transposed_K);
    clSetKernelArg(scale_dot_product_kernel, 2, sizeof(cl_mem), &S);
    clSetKernelArg(scale_dot_product_kernel, 3, sizeof(float), &dkRoot);
    clSetKernelArg(scale_dot_product_kernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(scale_dot_product_kernel, 5, sizeof(int), &embedDim);

    size_t seqLen_by_seqLen_size[2] = {
        (size_t)seqLen,
        (size_t)seqLen
    };

    clEnqueueNDRangeKernel(queue, scale_dot_product_kernel, 2, nullptr, seqLen_by_seqLen_size, nullptr, 0, nullptr, nullptr);

    // apply causal mask if enable
    if (useCausalMasking) {
        cl_kernel causalMaskKernel = gpu.kernel("applyCausalMask");
        float causalVal = -1e8f;

        clSetKernelArg(causalMaskKernel, 0, sizeof(cl_mem), &S);
        clSetKernelArg(causalMaskKernel, 1, sizeof(int), &seqLen);
        clSetKernelArg(causalMaskKernel, 2, sizeof(float), &causalVal);

        clEnqueueNDRangeKernel(queue, causalMaskKernel, 2, nullptr, seqLen_by_seqLen_size, nullptr, 0, nullptr, nullptr);
    }

    size_t limit = std::min({
        static_cast<size_t>(seqLen),
        deviceMaxWorkGroup,
        kernelMaxWorkGroup,
        size_t{256}
    });

    size_t localSize = 1;
    while (localSize <= limit / 2) {
        localSize *= 2;
    }

    // apply softmax per scores
    clSetKernelArg(softmaxKernel, 0, sizeof(cl_mem), &S);
    clSetKernelArg(softmaxKernel, 1, sizeof(int), &seqLen);
    clSetKernelArg(softmaxKernel, 2, localSize * sizeof(float), nullptr);

    size_t globalSize[1] = { 
        localSize * static_cast<size_t>(seqLen) 
    };

    size_t localSizeArray[1] = { 
        localSize 
    };

    clEnqueueNDRangeKernel(queue, softmaxKernel, 1, nullptr, globalSize, localSizeArray, 0, nullptr, nullptr );

    // perform dot product with weighted V and softmax probability scores for the final output
    clSetKernelArg(finalDotProduct, 0, sizeof(cl_mem), &V);
    clSetKernelArg(finalDotProduct, 1, sizeof(cl_mem), &S);
    clSetKernelArg(finalDotProduct, 2, sizeof(cl_mem), &outputBuffer);
    clSetKernelArg(finalDotProduct, 3, sizeof(int), &seqLen);   // rows
    clSetKernelArg(finalDotProduct, 4, sizeof(int), &seqLen);   // inputSize
    clSetKernelArg(finalDotProduct, 5, sizeof(int), &embedDim); // outputSize

    clEnqueueNDRangeKernel(queue, finalDotProduct, 2, nullptr, global_size, nullptr, 0, nullptr, nullptr);

    // read the final output
    clEnqueueReadBuffer(queue, outputBuffer, CL_TRUE, 0, sizeof(float) * size, output.Data(), 0, nullptr, nullptr);

    // return only the final output. Q, K, V, and S are stored on the GPU size
    Object result = Object::New(env);
    result.Set("Q", env.Undefined());
    result.Set("K", env.Undefined());
    result.Set("V", env.Undefined());
    result.Set("S", env.Undefined());
    result.Set("output", output);
    return result;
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
    result.Set("Q", Q);
    result.Set("K", K);
    result.Set("V", V);
    result.Set("S", S);
    result.Set("output", output);
    return result;
}

Napi::Value CoreSimpleAttentionBackward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array incomingDelta = info[0].As<Napi::Float32Array>();
    int embedDim = info[9].As<Napi::Number>().Int32Value();
    int seqLen = info[10].As<Napi::Number>().Int32Value();
    float dkRoot = info[11].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[12].As<Napi::Boolean>().Value();
    String modelID = info[13].As<Napi::String>().Utf8Value();
    String layerID = info[14].As<Napi::String>().Utf8Value();

    const int size = seqLen * embedDim;
    const int S_size = seqLen * seqLen;

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel transposeKernel = gpu.kernel("transpose2D");
    cl_kernel batchedDotProductKernel = gpu.kernel("batchedDotProduct");
    cl_kernel softmaxBackwardKernel = gpu.kernel("softmaxBackward");
    cl_kernel inputGradientKernel = gpu.kernel("simple_attention_input_gradient");
    cl_kernel accumulateGradsKernel = gpu.kernel("simple_attention_accumulate_projection_grads");

    // query OpenCL work-group limits for the row-wise softmax backward kernel
    cl_device_id device = nullptr;
    cl_int status = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);

    size_t deviceMaxWorkGroup = 0;
    size_t kernelMaxWorkGroup = 0;

    if (status == CL_SUCCESS) {
        status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(deviceMaxWorkGroup), &deviceMaxWorkGroup, nullptr);
    }

    if (status == CL_SUCCESS) {
        status = clGetKernelWorkGroupInfo(softmaxBackwardKernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernelMaxWorkGroup), &kernelMaxWorkGroup, nullptr);
    }

    if (status != CL_SUCCESS) {
        Napi::Error::New(env, "Failed to query OpenCL work-group limits").ThrowAsJavaScriptException();
        return env.Null();
    }

    // cached forward buffers
    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem layerInput = gpu.getInput(modelID, layerID);
    cl_mem Q = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_Q", static_cast<size_t>(size));
    cl_mem K = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_K", static_cast<size_t>(size));
    cl_mem V = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_V", static_cast<size_t>(size));
    cl_mem S = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_S", static_cast<size_t>(S_size));

    // buffers reused by this backward pass
    cl_mem delta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_incoming_delta", static_cast<size_t>(size));
    cl_mem transposedV = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_V_transposed", static_cast<size_t>(size));
    cl_mem transposedS = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_S_transposed", static_cast<size_t>(S_size));
    cl_mem dS = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dS", static_cast<size_t>(S_size));
    cl_mem dV = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dV", static_cast<size_t>(size));
    cl_mem dScores = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dScores", static_cast<size_t>(S_size));
    cl_mem transposedDScores = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dScores_transposed", static_cast<size_t>(S_size));
    cl_mem dQ = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dQ", static_cast<size_t>(size));
    cl_mem dK = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_dK", static_cast<size_t>(size));
    cl_mem dXBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_simple_attnetion_DX", static_cast<size_t>(size));
    cl_mem weightGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_weight_grads", weightGrads.ElementLength());
    cl_mem biasGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_bias_grads", biasGrads.ElementLength());

    const size_t weightGradsBytes = sizeof(float) * weightGrads.ElementLength();
    const size_t biasGradsBytes = sizeof(float) * biasGrads.ElementLength();

    // upload the incoming gradient and the existing accumulators
    clEnqueueWriteBuffer(queue, delta, CL_FALSE, 0, sizeof(float) * incomingDelta.ElementLength(), incomingDelta.Data(), 0, nullptr, nullptr);

    size_t seqByEmbedSize[2] = { static_cast<size_t>(seqLen), static_cast<size_t>(embedDim) };
    size_t seqBySeqSize[2] = { static_cast<size_t>(seqLen), static_cast<size_t>(seqLen) };

    // 1. transpose V and S
    clSetKernelArg(transposeKernel, 0, sizeof(cl_mem), &V);
    clSetKernelArg(transposeKernel, 1, sizeof(cl_mem), &transposedV);
    clSetKernelArg(transposeKernel, 2, sizeof(int), &seqLen);
    clSetKernelArg(transposeKernel, 3, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, transposeKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    clSetKernelArg(transposeKernel, 0, sizeof(cl_mem), &S);
    clSetKernelArg(transposeKernel, 1, sizeof(cl_mem), &transposedS);
    clSetKernelArg(transposeKernel, 2, sizeof(int), &seqLen);
    clSetKernelArg(transposeKernel, 3, sizeof(int), &seqLen);
    clEnqueueNDRangeKernel(queue, transposeKernel, 2, nullptr, seqBySeqSize, nullptr, 0, nullptr, nullptr);

    // 2. dS = incomingDelta * V^T so dS[t][s] = dot(incomingDelta[t], V[s])
    // x = delta [seqLen, embedDim], mat = transposedV [embedDim, seqLen]
    int embedInputSize = embedDim;
    int seqInputSize = seqLen;
    clSetKernelArg(batchedDotProductKernel, 0, sizeof(cl_mem), &transposedV);
    clSetKernelArg(batchedDotProductKernel, 1, sizeof(cl_mem), &delta);
    clSetKernelArg(batchedDotProductKernel, 2, sizeof(cl_mem), &dS);
    clSetKernelArg(batchedDotProductKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(batchedDotProductKernel, 4, sizeof(int), &embedInputSize);
    clSetKernelArg(batchedDotProductKernel, 5, sizeof(int), &seqInputSize);
    clEnqueueNDRangeKernel(queue, batchedDotProductKernel, 2, nullptr, seqBySeqSize, nullptr, 0, nullptr, nullptr);

    // 3. dV = S^T * incomingDelta
    // x = transposedS [seqLen, seqLen], mat = delta [seqLen, embedDim]
    clSetKernelArg(batchedDotProductKernel, 0, sizeof(cl_mem), &delta);
    clSetKernelArg(batchedDotProductKernel, 1, sizeof(cl_mem), &transposedS);
    clSetKernelArg(batchedDotProductKernel, 2, sizeof(cl_mem), &dV);
    clSetKernelArg(batchedDotProductKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(batchedDotProductKernel, 4, sizeof(int), &seqInputSize);
    clSetKernelArg(batchedDotProductKernel, 5, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, batchedDotProductKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 4. softmax backward, then scale by 1/dkRoot
    size_t limit = std::min({
        static_cast<size_t>(seqLen),
        deviceMaxWorkGroup,
        kernelMaxWorkGroup,
        size_t{256}
    });

    size_t localSize = 1;
    while (localSize <= limit / 2) {
        localSize *= 2;
    }

    int causalMaskFlag = useCausalMasking ? 1 : 0;
    clSetKernelArg(softmaxBackwardKernel, 0, sizeof(cl_mem), &S);
    clSetKernelArg(softmaxBackwardKernel, 1, sizeof(cl_mem), &dS);
    clSetKernelArg(softmaxBackwardKernel, 2, sizeof(cl_mem), &dScores);
    clSetKernelArg(softmaxBackwardKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(softmaxBackwardKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(softmaxBackwardKernel, 5, sizeof(float), &dkRoot);
    clSetKernelArg(softmaxBackwardKernel, 6, sizeof(int), &causalMaskFlag);
    clSetKernelArg(softmaxBackwardKernel, 7, localSize * sizeof(float), nullptr);

    size_t softmaxGlobalSize[1] = { localSize * static_cast<size_t>(seqLen) };
    size_t softmaxLocalSize[1] = { localSize };
    clEnqueueNDRangeKernel(queue, softmaxBackwardKernel, 1, nullptr, softmaxGlobalSize, softmaxLocalSize, 0, nullptr, nullptr);

    // 5. dQ = dScores * K
    // x = dScores [seqLen, seqLen], mat = K [seqLen, embedDim]
    clSetKernelArg(batchedDotProductKernel, 0, sizeof(cl_mem), &K);
    clSetKernelArg(batchedDotProductKernel, 1, sizeof(cl_mem), &dScores);
    clSetKernelArg(batchedDotProductKernel, 2, sizeof(cl_mem), &dQ);
    clSetKernelArg(batchedDotProductKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(batchedDotProductKernel, 4, sizeof(int), &seqInputSize);
    clSetKernelArg(batchedDotProductKernel, 5, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, batchedDotProductKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 6. dK = dScores^T * Q
    clSetKernelArg(transposeKernel, 0, sizeof(cl_mem), &dScores);
    clSetKernelArg(transposeKernel, 1, sizeof(cl_mem), &transposedDScores);
    clSetKernelArg(transposeKernel, 2, sizeof(int), &seqLen);
    clSetKernelArg(transposeKernel, 3, sizeof(int), &seqLen);
    clEnqueueNDRangeKernel(queue, transposeKernel, 2, nullptr, seqBySeqSize, nullptr, 0, nullptr, nullptr);

    clSetKernelArg(batchedDotProductKernel, 0, sizeof(cl_mem), &Q);
    clSetKernelArg(batchedDotProductKernel, 1, sizeof(cl_mem), &transposedDScores);
    clSetKernelArg(batchedDotProductKernel, 2, sizeof(cl_mem), &dK);
    clSetKernelArg(batchedDotProductKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(batchedDotProductKernel, 4, sizeof(int), &seqInputSize);
    clSetKernelArg(batchedDotProductKernel, 5, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, batchedDotProductKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 7. dX = dQ * Q_w^T + dK * K_w^T + dV * V_w^T
    clSetKernelArg(inputGradientKernel, 0, sizeof(cl_mem), &dQ);
    clSetKernelArg(inputGradientKernel, 1, sizeof(cl_mem), &dK);
    clSetKernelArg(inputGradientKernel, 2, sizeof(cl_mem), &dV);
    clSetKernelArg(inputGradientKernel, 3, sizeof(cl_mem), &weights);
    clSetKernelArg(inputGradientKernel, 4, sizeof(cl_mem), &dXBuffer);
    clSetKernelArg(inputGradientKernel, 5, sizeof(int), &seqLen);
    clSetKernelArg(inputGradientKernel, 6, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, inputGradientKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 8. accumulate QKV projection weight and bias gradients
    clSetKernelArg(accumulateGradsKernel, 0, sizeof(cl_mem), &layerInput);
    clSetKernelArg(accumulateGradsKernel, 1, sizeof(cl_mem), &dQ);
    clSetKernelArg(accumulateGradsKernel, 2, sizeof(cl_mem), &dK);
    clSetKernelArg(accumulateGradsKernel, 3, sizeof(cl_mem), &dV);
    clSetKernelArg(accumulateGradsKernel, 4, sizeof(cl_mem), &weightGradsBuffer);
    clSetKernelArg(accumulateGradsKernel, 5, sizeof(cl_mem), &biasGradsBuffer);
    clSetKernelArg(accumulateGradsKernel, 6, sizeof(int), &seqLen);
    clSetKernelArg(accumulateGradsKernel, 7, sizeof(int), &embedDim);

    size_t embedByEmbedSize[2] = { static_cast<size_t>(embedDim), static_cast<size_t>(embedDim) };
    clEnqueueNDRangeKernel(queue, accumulateGradsKernel, 2, nullptr, embedByEmbedSize, nullptr, 0, nullptr, nullptr);

    // read back the input gradient and the updated gradient accumulators
    Float32Array dX = Float32Array::New(env, size);
    clEnqueueReadBuffer(queue, dXBuffer, CL_TRUE, 0, sizeof(float) * size, dX.Data(), 0, nullptr, nullptr);

    Object result = Object::New(env);
    result.Set("delta", dX);
    result.Set("weightGrads", env.Undefined());
    result.Set("biasGrads", env.Undefined());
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

    // transposed V
    transpose2D(v, seqLen, embedDim, transposedV.Data());

    // run dot product using transposed V and incoming delta per t to get dS
    #pragma omp parallel for
    for (int t = 0; t < seqLen; t++) {
        dotProduct(
            incomingDelta.Data() + t * embedDim,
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
    if (getComputeBackendType() == "opencl") return CoreSimpleAttention_GPU(info);
    return CoreSimpleAttention_CPU(info);
}

Napi::Value SimpleAttentionBackward_Wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return CoreSimpleAttentionBackward_GPU(info);
    return CoreSimpleAttentionBackward_CPU(info);
}

void simple_attention_function(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreSimpleAttention", Napi::Function::New(env, SimpleAttention_wrapper));
    exports.Set("CoreSimpleAttentionBackward", Napi::Function::New(env, SimpleAttentionBackward_Wrapper));
}