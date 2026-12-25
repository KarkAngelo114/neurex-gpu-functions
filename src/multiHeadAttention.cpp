#include <napi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "globals/globals.h"
#include "gpu/gpu_context.h"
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

static void accumulateMhaProjectionGradients(const float* queryDelta, const float* keyDelta, const float* valueDelta, const float* outputDelta, const float* mhaOutput, const float* layerInput, float* weightGrads, float* biasGrads, int embedDim, int seqLen) {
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

// Computes the power-of-two local work size used by the row-wise softmax kernels.
static bool computeSoftmaxLocalSize(cl_command_queue queue, cl_kernel kernel, int rowLength, size_t& localSizeOut, Napi::Env env) {
    cl_device_id device = nullptr;
    cl_int status = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);

    size_t deviceMaxWorkGroup = 0;
    size_t kernelMaxWorkGroup = 0;

    if (status == CL_SUCCESS) {
        status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(deviceMaxWorkGroup), &deviceMaxWorkGroup, nullptr);
    }

    if (status == CL_SUCCESS) {
        status = clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernelMaxWorkGroup), &kernelMaxWorkGroup, nullptr);
    }

    if (status != CL_SUCCESS) {
        Napi::Error::New(env, "Failed to query OpenCL work-group limits").ThrowAsJavaScriptException();
        return false;
    }

    size_t limit = std::min({
        static_cast<size_t>(rowLength),
        deviceMaxWorkGroup,
        kernelMaxWorkGroup,
        size_t{256}
    });

    size_t localSize = 1;
    while (localSize <= limit / 2) {
        localSize *= 2;
    }

    localSizeOut = localSize;
    return true;
}

Napi::Value CoreMultiHeadAttention_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    int embedDim = info[3].As<Napi::Number>().Int32Value();
    int seqLen = info[4].As<Napi::Number>().Int32Value();
    int numHeads = info[5].As<Napi::Number>().Int32Value();
    int headDim = info[6].As<Napi::Number>().Int32Value();
    float dkRoot = info[7].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[8].As<Napi::Boolean>().Value();
    String modelID = info[9].As<Napi::String>().Utf8Value();
    String layerID = info[10].As<Napi::String>().Utf8Value();

    const int size = seqLen * embedDim;
    const int scoresSize = numHeads * seqLen * seqLen;

    Float32Array finalOutput = getOrCreateBuffer(env, modelID, layerID + "_mha_final_output", size);

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel projectToQKV_kernel = gpu.kernel("projectQKV");
    cl_kernel scoresKernel = gpu.kernel("mhaScaleDotProduct");
    cl_kernel causalMaskKernel = gpu.kernel("mhaApplyCausalMask");
    cl_kernel softmaxKernel = gpu.kernel("applySoftmax");
    cl_kernel attentionOutputKernel = gpu.kernel("mhaAttentionOutput");
    cl_kernel outputProjectionKernel = gpu.kernel("mhaOutputProjection");

    // cached buffers (reused by the backward pass)
    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem biases = gpu.getBiases(modelID, layerID);
    cl_mem input = gpu.getOrCreate_Input(modelID, layerID, static_cast<size_t>(size));
    cl_mem Q = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_Q", static_cast<size_t>(size));
    cl_mem K = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_K", static_cast<size_t>(size));
    cl_mem V = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_V", static_cast<size_t>(size));
    cl_mem S_perHead = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_scores", static_cast<size_t>(scoresSize));
    cl_mem mhaOutput = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_output", static_cast<size_t>(size));
    cl_mem finalOutputBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_final_output_gpu", static_cast<size_t>(size));

    clEnqueueWriteBuffer(queue, input, CL_FALSE, 0, sizeof(float) * size, inputTensor.Data(), 0, nullptr, nullptr);

    size_t seqByEmbedSize[2] = { static_cast<size_t>(seqLen), static_cast<size_t>(embedDim) };
    size_t scoreGridSize[3] = { static_cast<size_t>(seqLen), static_cast<size_t>(seqLen), static_cast<size_t>(numHeads) };
    size_t headOutputGridSize[3] = { static_cast<size_t>(seqLen), static_cast<size_t>(headDim), static_cast<size_t>(numHeads) };

    // 1. project input to Q, K, and V
    clSetKernelArg(projectToQKV_kernel, 0, sizeof(cl_mem), &input);
    clSetKernelArg(projectToQKV_kernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(projectToQKV_kernel, 2, sizeof(cl_mem), &biases);
    clSetKernelArg(projectToQKV_kernel, 3, sizeof(cl_mem), &Q);
    clSetKernelArg(projectToQKV_kernel, 4, sizeof(cl_mem), &K);
    clSetKernelArg(projectToQKV_kernel, 5, sizeof(cl_mem), &V);
    clSetKernelArg(projectToQKV_kernel, 6, sizeof(int), &seqLen);
    clSetKernelArg(projectToQKV_kernel, 7, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, projectToQKV_kernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 2. scaled dot-product scores for each head
    clSetKernelArg(scoresKernel, 0, sizeof(cl_mem), &Q);
    clSetKernelArg(scoresKernel, 1, sizeof(cl_mem), &K);
    clSetKernelArg(scoresKernel, 2, sizeof(cl_mem), &S_perHead);
    clSetKernelArg(scoresKernel, 3, sizeof(float), &dkRoot);
    clSetKernelArg(scoresKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(scoresKernel, 5, sizeof(int), &embedDim);
    clSetKernelArg(scoresKernel, 6, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, scoresKernel, 3, nullptr, scoreGridSize, nullptr, 0, nullptr, nullptr);

    // 3. apply causal masking if enabled
    if (useCausalMasking) {
        float causalVal = -1e9f;

        clSetKernelArg(causalMaskKernel, 0, sizeof(cl_mem), &S_perHead);
        clSetKernelArg(causalMaskKernel, 1, sizeof(int), &seqLen);
        clSetKernelArg(causalMaskKernel, 2, sizeof(float), &causalVal);
        clEnqueueNDRangeKernel(queue, causalMaskKernel, 3, nullptr, scoreGridSize, nullptr, 0, nullptr, nullptr);
    }

    // 4. apply softmax to every score row of every head
    size_t localSize = 1;
    if (!computeSoftmaxLocalSize(queue, softmaxKernel, seqLen, localSize, env)) {
        return env.Null();
    }

    int softmaxRows = numHeads * seqLen;
    clSetKernelArg(softmaxKernel, 0, sizeof(cl_mem), &S_perHead);
    clSetKernelArg(softmaxKernel, 1, sizeof(int), &seqLen);
    clSetKernelArg(softmaxKernel, 2, localSize * sizeof(float), nullptr);

    size_t softmaxGlobalSize[1] = { localSize * static_cast<size_t>(softmaxRows) };
    size_t softmaxLocalSize[1] = { localSize };
    clEnqueueNDRangeKernel(queue, softmaxKernel, 1, nullptr, softmaxGlobalSize, softmaxLocalSize, 0, nullptr, nullptr);

    // 5. dot each score row with its head values
    clSetKernelArg(attentionOutputKernel, 0, sizeof(cl_mem), &S_perHead);
    clSetKernelArg(attentionOutputKernel, 1, sizeof(cl_mem), &V);
    clSetKernelArg(attentionOutputKernel, 2, sizeof(cl_mem), &mhaOutput);
    clSetKernelArg(attentionOutputKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(attentionOutputKernel, 4, sizeof(int), &embedDim);
    clSetKernelArg(attentionOutputKernel, 5, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, attentionOutputKernel, 3, nullptr, headOutputGridSize, nullptr, 0, nullptr, nullptr);

    // 6. apply the output projection
    clSetKernelArg(outputProjectionKernel, 0, sizeof(cl_mem), &mhaOutput);
    clSetKernelArg(outputProjectionKernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(outputProjectionKernel, 2, sizeof(cl_mem), &biases);
    clSetKernelArg(outputProjectionKernel, 3, sizeof(cl_mem), &finalOutputBuffer);
    clSetKernelArg(outputProjectionKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(outputProjectionKernel, 5, sizeof(int), &embedDim);
    
    clEnqueueNDRangeKernel(queue, outputProjectionKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // read back the final output
    clEnqueueReadBuffer(queue, finalOutputBuffer, CL_TRUE, 0, sizeof(float) * size, finalOutput.Data(), 0, nullptr, nullptr);

    // return only the final output. Other buffers are cached on the GPU for backpropagation
    Napi::Object result = Napi::Object::New(env);
    result.Set("Q", env.Undefined());
    result.Set("K", env.Undefined());
    result.Set("V", env.Undefined());
    result.Set("mhaOutput", env.Undefined());
    result.Set("S_perHead", env.Undefined());
    result.Set("finalOutput", finalOutput);
    return result;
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

    int matrixSize = embedDim * embedDim;
    int inputSize = seqLen * embedDim;
    int scoresSize = numHeads * seqLen * seqLen;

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

Napi::Value CoreMultiHeadAttentionBackward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Float32Array incomingDelta = info[0].As<Napi::Float32Array>();
    Float32Array weightGrads = info[8].As<Napi::Float32Array>();
    Float32Array biasGrads = info[9].As<Napi::Float32Array>();
    int embedDim = info[10].As<Napi::Number>().Int32Value();
    int seqLen = info[11].As<Napi::Number>().Int32Value();
    int numHeads = info[12].As<Napi::Number>().Int32Value();
    int headDim = info[13].As<Napi::Number>().Int32Value();
    float dkRoot = info[14].As<Napi::Number>().FloatValue();
    bool useCausalMasking = info[15].As<Napi::Boolean>().Value();
    String modelID = info[16].As<Napi::String>().Utf8Value();
    String layerID = info[17].As<Napi::String>().Utf8Value();

    const int size = seqLen * embedDim;
    const int scoresSize = numHeads * seqLen * seqLen;

    Float32Array dX = getOrCreateBuffer(env, modelID, layerID + "_mha_final_delta", size);

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_kernel outputDeltaKernel = gpu.kernel("mhaOutputDelta");
    cl_kernel scoreDeltaKernel = gpu.kernel("mhaScoreDelta");
    cl_kernel valueDeltaKernel = gpu.kernel("mhaValueDelta");
    cl_kernel softmaxBackwardKernel = gpu.kernel("softmaxBackward");
    cl_kernel queryDeltaKernel = gpu.kernel("mhaQueryDelta");
    cl_kernel keyDeltaKernel = gpu.kernel("mhaKeyDelta");
    cl_kernel inputGradientKernel = gpu.kernel("simple_attention_input_gradient");
    cl_kernel accumulateQKVGradsKernel = gpu.kernel("simple_attention_accumulate_projection_grads");
    cl_kernel accumulateOGradsKernel = gpu.kernel("mha_accumulate_output_projection_grads");

    // cached forward buffers (do not overwrite them)
    cl_mem weights = gpu.getWeights(modelID, layerID);
    cl_mem layerInput = gpu.getInput(modelID, layerID);
    cl_mem Q = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_Q", static_cast<size_t>(size));
    cl_mem K = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_K", static_cast<size_t>(size));
    cl_mem V = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_V", static_cast<size_t>(size));
    cl_mem S = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_scores", static_cast<size_t>(scoresSize));
    cl_mem mhaOutput = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_output", static_cast<size_t>(size));

    // buffers reused by this backward pass
    cl_mem delta = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_incoming_delta", static_cast<size_t>(size));
    cl_mem dMhaOutput = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dMhaOutput", static_cast<size_t>(size));
    cl_mem dS = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dS", static_cast<size_t>(scoresSize));
    cl_mem dScores = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dScores", static_cast<size_t>(scoresSize));
    cl_mem dQ = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dQ", static_cast<size_t>(size));
    cl_mem dK = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dK", static_cast<size_t>(size));
    cl_mem dV = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dV", static_cast<size_t>(size));
    cl_mem dXBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_mha_dX", static_cast<size_t>(size));
    cl_mem weightGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_weight_grads", weightGrads.ElementLength());
    cl_mem biasGradsBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID + "_bias_grads", biasGrads.ElementLength());

    clEnqueueWriteBuffer(queue, delta, CL_FALSE, 0, sizeof(float) * incomingDelta.ElementLength(), incomingDelta.Data(), 0, nullptr, nullptr);

    size_t seqByEmbedSize[2] = { static_cast<size_t>(seqLen), static_cast<size_t>(embedDim) };
    size_t embedByEmbedSize[2] = { static_cast<size_t>(embedDim), static_cast<size_t>(embedDim) };
    size_t scoreGridSize[3] = { static_cast<size_t>(seqLen), static_cast<size_t>(seqLen), static_cast<size_t>(numHeads) };
    size_t headVectorGridSize[3] = { static_cast<size_t>(seqLen), static_cast<size_t>(headDim), static_cast<size_t>(numHeads) };

    // 1. dMhaOutput = incomingDelta * O_w^T
    clSetKernelArg(outputDeltaKernel, 0, sizeof(cl_mem), &delta);
    clSetKernelArg(outputDeltaKernel, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(outputDeltaKernel, 2, sizeof(cl_mem), &dMhaOutput);
    clSetKernelArg(outputDeltaKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(outputDeltaKernel, 4, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, outputDeltaKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 2. dS per head = dMhaOutput * V_head^T
    clSetKernelArg(scoreDeltaKernel, 0, sizeof(cl_mem), &dMhaOutput);
    clSetKernelArg(scoreDeltaKernel, 1, sizeof(cl_mem), &V);
    clSetKernelArg(scoreDeltaKernel, 2, sizeof(cl_mem), &dS);
    clSetKernelArg(scoreDeltaKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(scoreDeltaKernel, 4, sizeof(int), &embedDim);
    clSetKernelArg(scoreDeltaKernel, 5, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, scoreDeltaKernel, 3, nullptr, scoreGridSize, nullptr, 0, nullptr, nullptr);

    // 3. dV per head = S_head^T * dMhaOutput
    clSetKernelArg(valueDeltaKernel, 0, sizeof(cl_mem), &S);
    clSetKernelArg(valueDeltaKernel, 1, sizeof(cl_mem), &dMhaOutput);
    clSetKernelArg(valueDeltaKernel, 2, sizeof(cl_mem), &dV);
    clSetKernelArg(valueDeltaKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(valueDeltaKernel, 4, sizeof(int), &embedDim);
    clSetKernelArg(valueDeltaKernel, 5, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, valueDeltaKernel, 3, nullptr, headVectorGridSize, nullptr, 0, nullptr, nullptr);

    // 4. softmax backward, then scale by 1/dkRoot
    size_t localSize = 1;
    if (!computeSoftmaxLocalSize(queue, softmaxBackwardKernel, seqLen, localSize, env)) {
        return env.Null();
    }

    int softmaxRows = numHeads * seqLen;
    int causalMaskFlag = useCausalMasking ? 1 : 0;

    clSetKernelArg(softmaxBackwardKernel, 0, sizeof(cl_mem), &S);
    clSetKernelArg(softmaxBackwardKernel, 1, sizeof(cl_mem), &dS);
    clSetKernelArg(softmaxBackwardKernel, 2, sizeof(cl_mem), &dScores);
    clSetKernelArg(softmaxBackwardKernel, 3, sizeof(int), &softmaxRows);
    clSetKernelArg(softmaxBackwardKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(softmaxBackwardKernel, 5, sizeof(float), &dkRoot);
    clSetKernelArg(softmaxBackwardKernel, 6, sizeof(int), &causalMaskFlag);
    clSetKernelArg(softmaxBackwardKernel, 7, localSize * sizeof(float), nullptr);

    size_t softmaxGlobalSize[1] = { localSize * static_cast<size_t>(softmaxRows) };
    size_t softmaxLocalSize[1] = { localSize };
    clEnqueueNDRangeKernel(queue, softmaxBackwardKernel, 1, nullptr, softmaxGlobalSize, softmaxLocalSize, 0, nullptr, nullptr);

    // 5. dQ per head = dScores_head * K_head
    clSetKernelArg(queryDeltaKernel, 0, sizeof(cl_mem), &dScores);
    clSetKernelArg(queryDeltaKernel, 1, sizeof(cl_mem), &K);
    clSetKernelArg(queryDeltaKernel, 2, sizeof(cl_mem), &dQ);
    clSetKernelArg(queryDeltaKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(queryDeltaKernel, 4, sizeof(int), &embedDim);
    clSetKernelArg(queryDeltaKernel, 5, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, queryDeltaKernel, 3, nullptr, headVectorGridSize, nullptr, 0, nullptr, nullptr);

    // 6. dK per head = dScores_head^T * Q_head
    clSetKernelArg(keyDeltaKernel, 0, sizeof(cl_mem), &dScores);
    clSetKernelArg(keyDeltaKernel, 1, sizeof(cl_mem), &Q);
    clSetKernelArg(keyDeltaKernel, 2, sizeof(cl_mem), &dK);
    clSetKernelArg(keyDeltaKernel, 3, sizeof(int), &seqLen);
    clSetKernelArg(keyDeltaKernel, 4, sizeof(int), &embedDim);
    clSetKernelArg(keyDeltaKernel, 5, sizeof(int), &headDim);
    clEnqueueNDRangeKernel(queue, keyDeltaKernel, 3, nullptr, headVectorGridSize, nullptr, 0, nullptr, nullptr);

    // 7. dX = dQ * Q_w^T + dK * K_w^T + dV * V_w^T
    clSetKernelArg(inputGradientKernel, 0, sizeof(cl_mem), &dQ);
    clSetKernelArg(inputGradientKernel, 1, sizeof(cl_mem), &dK);
    clSetKernelArg(inputGradientKernel, 2, sizeof(cl_mem), &dV);
    clSetKernelArg(inputGradientKernel, 3, sizeof(cl_mem), &weights);
    clSetKernelArg(inputGradientKernel, 4, sizeof(cl_mem), &dXBuffer);
    clSetKernelArg(inputGradientKernel, 5, sizeof(int), &seqLen);
    clSetKernelArg(inputGradientKernel, 6, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, inputGradientKernel, 2, nullptr, seqByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 8. accumulate Q, K, and V projection weight and bias gradients
    clSetKernelArg(accumulateQKVGradsKernel, 0, sizeof(cl_mem), &layerInput);
    clSetKernelArg(accumulateQKVGradsKernel, 1, sizeof(cl_mem), &dQ);
    clSetKernelArg(accumulateQKVGradsKernel, 2, sizeof(cl_mem), &dK);
    clSetKernelArg(accumulateQKVGradsKernel, 3, sizeof(cl_mem), &dV);
    clSetKernelArg(accumulateQKVGradsKernel, 4, sizeof(cl_mem), &weightGradsBuffer);
    clSetKernelArg(accumulateQKVGradsKernel, 5, sizeof(cl_mem), &biasGradsBuffer);
    clSetKernelArg(accumulateQKVGradsKernel, 6, sizeof(int), &seqLen);
    clSetKernelArg(accumulateQKVGradsKernel, 7, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, accumulateQKVGradsKernel, 2, nullptr, embedByEmbedSize, nullptr, 0, nullptr, nullptr);

    // 9. accumulate O projection weight and bias gradients
    clSetKernelArg(accumulateOGradsKernel, 0, sizeof(cl_mem), &mhaOutput);
    clSetKernelArg(accumulateOGradsKernel, 1, sizeof(cl_mem), &dMhaOutput);
    clSetKernelArg(accumulateOGradsKernel, 2, sizeof(cl_mem), &weightGradsBuffer);
    clSetKernelArg(accumulateOGradsKernel, 3, sizeof(cl_mem), &biasGradsBuffer);
    clSetKernelArg(accumulateOGradsKernel, 4, sizeof(int), &seqLen);
    clSetKernelArg(accumulateOGradsKernel, 5, sizeof(int), &embedDim);
    clEnqueueNDRangeKernel(queue, accumulateOGradsKernel, 2, nullptr, embedByEmbedSize, nullptr, 0, nullptr, nullptr);

    // read back the input gradient
    clEnqueueReadBuffer(queue, dXBuffer, CL_TRUE, 0, sizeof(float) * size, dX.Data(), 0, nullptr, nullptr);

    Napi::Object result = Napi::Object::New(env);
    result.Set("delta", dX);
    result.Set("weightGrads", weightGrads);
    result.Set("biasGrads", biasGrads);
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
    if (getComputeBackendType() == "opencl") return CoreMultiHeadAttention_GPU(info);
    return CoreMultiHeadAttention_CPU(info);
}

Napi::Value MHA_backward_wrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") return CoreMultiHeadAttentionBackward_GPU(info);
    return CoreMultiHeadAttentionBackward_CPU(info);
}

void multiHeadAttention(Napi::Env env, Napi::Object exports) {
    exports.Set("CoreMultiHeadAttention", Napi::Function::New(env, MHA_Wrapper));
    exports.Set("CoreMultiHeadAttentionBackward", Napi::Function::New(env, MHA_backward_wrapper));
}
