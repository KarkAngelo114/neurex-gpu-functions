#include <napi.h>
#include <omp.h>
#include "gpu/gpu_context.h"
#include "globals/globals.h"
#include <CL/cl.h>
#include <cmath>

Napi::Value GradientClipping_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array weightGrads_array = info[0].As<Napi::Float32Array>();
    Napi::Float32Array biasGrads_array = info[1].As<Napi::Float32Array>();
    float threshold = info[2].As<Napi::Number>().FloatValue();
    bool useBias = info[3].As<Napi::Boolean>().Value();
    std::string modelID = info[4].As<Napi::String>().Utf8Value();
    std::string layerID = info[5].As<Napi::String>().Utf8Value();

    int weightGrads_size = weightGrads_array.ElementLength();
    float* weightGrads = weightGrads_array.Data();
    float weightGrads_norm = 0.0f;

    #pragma omp unroll partial(4)
    for (int i = 0; i < weightGrads_size; i++) {
        weightGrads_norm += weightGrads[i] * weightGrads[i];
    }

    weightGrads_norm = std::sqrt(weightGrads_norm);

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_context context = gpu.context();
    cl_kernel kernel = gpu.kernel("gradientClipping");

    if (weightGrads_norm > threshold) {
        float scalingVal = threshold / weightGrads_norm;

        cl_mem input =  gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_weight_grads", static_cast<size_t>(weightGrads_size));
        
        clSetKernelArg(kernel, 0, sizeof(cl_mem), &input);
        clSetKernelArg(kernel, 1, sizeof(float), &scalingVal);
        clSetKernelArg(kernel, 2, sizeof(int), &weightGrads_size);

        size_t globalSize = (size_t)weightGrads_size;
        clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &globalSize, nullptr, 0, nullptr, nullptr);
    }

    if (useBias) {
        int biasGrads_size = biasGrads_array.ElementLength();
        float* biasGrads = biasGrads_array.Data();
        float biasGrads_norm = 0.0f;

        #pragma omp unroll partial(4)
        for (int i = 0; i < biasGrads_size; i++) {
            biasGrads_norm += biasGrads[i] * biasGrads[i];
        }

        biasGrads_norm = std::sqrt(biasGrads_norm);

        if (biasGrads_norm > threshold) {
            float scalingVal = threshold / biasGrads_norm;

            cl_mem input =  gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_bias_grads", static_cast<size_t>(biasGrads_size));
            
            clSetKernelArg(kernel, 0, sizeof(cl_mem), &input);
            clSetKernelArg(kernel, 1, sizeof(float), &scalingVal);
            clSetKernelArg(kernel, 2, sizeof(int), &biasGrads_size);

            size_t globalSize = (size_t)biasGrads_size;
            clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &globalSize, nullptr, 0, nullptr, nullptr);
        }
    }

    Napi::Object output = Napi::Object::New(env);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);

    return output;
}

Napi::Value GradientClipping_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array weightGrads_array = info[0].As<Napi::Float32Array>();
    Napi::Float32Array biasGrads_array = info[1].As<Napi::Float32Array>();
    float threshold = info[2].As<Napi::Number>().FloatValue();
    bool useBias = info[3].As<Napi::Boolean>().Value();

    int weightGrads_size = weightGrads_array.ElementLength();
    float* weightGrads = weightGrads_array.Data();
    float weightGrads_norm = 0.0f;

    #pragma omp unroll partial(4)
    for (int i = 0; i < weightGrads_size; i++) {
        weightGrads_norm += weightGrads[i] * weightGrads[i];
    }

    weightGrads_norm = std::sqrt(weightGrads_norm);

    if (weightGrads_norm > threshold) {
        float scalingVal = threshold / weightGrads_norm;

        #pragma omp unroll partial(4)
        for (int i = 0; i < weightGrads_size; i++) {
            weightGrads[i] *= scalingVal;
        }
    }

    if (useBias) {
        int biasGrads_size = biasGrads_array.ElementLength();
        float* biasGrads = biasGrads_array.Data();
        float biasGrads_norm = 0.0f;

        #pragma omp unroll partial(4)
        for (int i = 0; i < biasGrads_size; i++) {
            biasGrads_norm += biasGrads[i] * biasGrads[i];
        }

        biasGrads_norm = std::sqrt(biasGrads_norm);

        if (biasGrads_norm > threshold) {
            float scalingVal = threshold / biasGrads_norm;

            #pragma omp unroll partial(4)
            for (int i = 0; i < biasGrads_size; i++) {
                biasGrads[i] *= scalingVal;
            }
        }
    }

    Napi::Object output = Napi::Object::New(env);
    output.Set("weightGrads", weightGrads_array);
    output.Set("biasGrads", biasGrads_array);

    return output;
}

Napi::Value LayerNorm_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    int size = info[1].As<Napi::Number>().Int32Value();
    Napi::Float32Array gammaTensor = info[2].As<Napi::Float32Array>();
    Napi::Float32Array betaTensor = info[3].As<Napi::Float32Array>();
    float eps = info[4].As<Napi::Number>().FloatValue();
    std::string modelID = info[5].As<Napi::String>().Utf8Value();
    std::string layerID = info[6].As<Napi::String>().Utf8Value();

    float* input = inputTensor.Data();
    int deltaSize = inputTensor.ElementLength();

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_context context = gpu.context();
    cl_kernel kernel = gpu.kernel("layer_norm_standard_size");

    // compute mean
    float mean = 0.0f;
    
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        mean += input[i];
    }

    // scale mean
    mean /= size;

    // compute variance
    float variance = 0.0f;
    
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        float diff = input[i] - mean;
        variance += diff * diff;
    }

    // scale variance
    variance /= size;
    
    // get standardization value by getting the square root of sum of variance and epsilon
    float std = std::sqrt(variance + eps);

    cl_mem _input= gpu.getOrCreate_Input(modelID, layerID, static_cast<size_t>(size));
    clEnqueueWriteBuffer(queue, _input, CL_FALSE, 0, sizeof(float) * deltaSize, inputTensor.Data(), 0, nullptr, nullptr);
    
    cl_mem _gamma = gpu.getWeights(modelID, layerID);
    cl_mem _beta = gpu.getBiases(modelID, layerID);
    cl_mem output = gpu.getOrCreate_ActivationOutput(modelID, layerID, static_cast<size_t>(size));

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &_input);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &_gamma);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &_beta);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), &output);
    clSetKernelArg(kernel, 4, sizeof(float), &mean);
    clSetKernelArg(kernel, 5, sizeof(float), &std);
    clSetKernelArg(kernel, 6, sizeof(int), &size);

    size_t globalSize = (size_t)size;

    Napi::Float32Array outputTensor = getOrCreateBuffer(env, modelID, layerID+"_layerNorm_forward", size);
    clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &globalSize, nullptr, 0, nullptr, nullptr);
    
    clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(float)* size, outputTensor.Data(), 0, nullptr, nullptr);

    return outputTensor;
}

Napi::Value LayerNorm_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array inputTensor = info[0].As<Napi::Float32Array>();
    int size = info[1].As<Napi::Number>().Int32Value();
    Napi::Float32Array gammaTensor = info[2].As<Napi::Float32Array>();
    Napi::Float32Array betaTensor = info[3].As<Napi::Float32Array>();
    float eps = info[4].As<Napi::Number>().FloatValue();
    std::string modelID = info[5].As<Napi::String>().Utf8Value();
    std::string layerID = info[6].As<Napi::String>().Utf8Value();

    Napi::Float32Array outputTensor = getOrCreateBuffer(env, modelID, layerID+"_layerNorm_forward", size);

    float* input = inputTensor.Data();
    float* gamma = gammaTensor.Data();
    float* beta = betaTensor.Data();
    float* output = outputTensor.Data();

    float mean = 0.0f;
    
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        mean += input[i];
    }

    mean /= size;

    float variance = 0.0f;
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        float diff = input[i] - mean;
        variance += diff * diff;
    }

    variance /= size;

    float std = std::sqrt(variance + eps);

    #pragma omp parallel for
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        float xHat = (input[i] - mean) / std;
        output[i] = gamma[i] * xHat + beta[i];
    }

    return outputTensor;
}

Napi::Value LayerNormBackward_GPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array dy = info[0].As<Napi::Float32Array>();
    Napi::Float32Array x = info[1].As<Napi::Float32Array>();
    Napi::Float32Array Gamma = info[2].As<Napi::Float32Array>();
    Napi::Float32Array weight_grads = info[3].As<Napi::Float32Array>();
    Napi::Float32Array bias_grads = info[4].As<Napi::Float32Array>();
    int size = info[5].As<Napi::Number>().Int32Value();
    float eps = info[6].As<Napi::Number>().FloatValue();
    std::string modelID = info[7].As<Napi::String>().Utf8Value();
    std::string layerID = info[8].As<Napi::String>().Utf8Value();

    if (size <= 0 ||dy.ElementLength() < static_cast<size_t>(size) || x.ElementLength() < static_cast<size_t>(size)) {
        Napi::TypeError::New(env,"Invalid layer normalization input size").ThrowAsJavaScriptException();
        return env.Null();
    }

    Napi::Float32Array dx = getOrCreateBuffer(env, modelID, layerID+"_dx", size);

    auto& gpu = GpuContext::instance();
    cl_command_queue queue = gpu.queue();
    cl_context context = gpu.context();
    cl_kernel kernel = gpu.kernel("layer_norm_backward_one");
    cl_kernel gradientAccumulationKernel = gpu.kernel("accumulate_gamma_beta_grads");


    cl_mem xBuffer = gpu.getInput(modelID, layerID);
    cl_mem dyBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_dyBuffer", static_cast<size_t>(size));
    clEnqueueWriteBuffer(queue, dyBuffer, CL_FALSE, 0, sizeof(float) * size, dy.Data(), 0, nullptr, nullptr);
    cl_mem gammaBuffer = gpu.getWeights(modelID, layerID);
    cl_mem dxBuffer = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_dxBuffer", static_cast<size_t>(size));
    cl_mem dgammaBuffer = gpu.getOrCreate_dGamma(modelID, layerID, static_cast<size_t>(size)); // create cacheable dGamma
    cl_mem dbetaBuffer = gpu.getOrCreate_dBeta(modelID, layerID, static_cast<size_t>(size)); // create cacheable dBeta
    cl_mem gammaGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_weight_grads", static_cast<size_t>(size));
    cl_mem betaGrads = gpu.getOrCreateOpenCLBuffer(modelID, layerID+"_bias_grads", static_cast<size_t>(size));

    // Find the device and a legal power-of-two workgroup size.
    cl_device_id device = nullptr;

    clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);

    size_t deviceMaxWorkGroup = 1;
    size_t kernelMaxWorkGroup = 1;

    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(deviceMaxWorkGroup), &deviceMaxWorkGroup, nullptr);

    clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kernelMaxWorkGroup), &kernelMaxWorkGroup, nullptr);

    size_t maxWorkGroup = deviceMaxWorkGroup;

    if (kernelMaxWorkGroup < maxWorkGroup) {
        maxWorkGroup = kernelMaxWorkGroup;
    }

    size_t localSize = 1;
    size_t limit = static_cast<size_t>(size);

    if (limit > maxWorkGroup) {
        limit = maxWorkGroup;
    }

    while ((localSize * 2) <= limit) {
        localSize *= 2;
    }

    // Arguments 0-7 are normal arguments. Argument 8 is dynamic local memory.
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &xBuffer);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &dyBuffer);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &gammaBuffer);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), &dxBuffer);
    clSetKernelArg(kernel, 4, sizeof(cl_mem), &dgammaBuffer);
    clSetKernelArg(kernel, 5, sizeof(cl_mem), &dbetaBuffer);
    clSetKernelArg(kernel, 6, sizeof(int), &size);
    clSetKernelArg(kernel, 7, sizeof(float), &eps);

    // One float per work item in the workgroup.
    clSetKernelArg(kernel, 8, localSize * sizeof(float), nullptr);
    size_t globalSize = localSize;

    clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &globalSize, &localSize, 0, nullptr, nullptr);
    
    // gradient accumulation kernel
    clSetKernelArg(gradientAccumulationKernel, 0, sizeof(cl_mem), &dgammaBuffer);
    clSetKernelArg(gradientAccumulationKernel, 1, sizeof(cl_mem), &dbetaBuffer);
    clSetKernelArg(gradientAccumulationKernel, 2, sizeof(cl_mem), &gammaGrads);
    clSetKernelArg(gradientAccumulationKernel, 3, sizeof(cl_mem), &betaGrads);
    clSetKernelArg(gradientAccumulationKernel, 4, sizeof(int), &size);

    clEnqueueNDRangeKernel(queue, gradientAccumulationKernel, 1, nullptr, &globalSize, nullptr, 0, nullptr, nullptr);
    
    clEnqueueReadBuffer(queue, dxBuffer, CL_TRUE, 0, sizeof(float) * size, dx.Data(), 0, nullptr, nullptr);

    Napi::Object output = Napi::Object::New(env);
    output.Set("delta", dx);
    output.Set("weightGrads", weight_grads);
    output.Set("biasGrads", bias_grads);

    return output;
}

Napi::Value LayerNormBackward_CPU(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    Napi::Float32Array dy = info[0].As<Napi::Float32Array>();
    Napi::Float32Array x = info[1].As<Napi::Float32Array>();
    Napi::Float32Array Gamma = info[2].As<Napi::Float32Array>();
    Napi::Float32Array weight_grads = info[3].As<Napi::Float32Array>();
    Napi::Float32Array bias_grads = info[4].As<Napi::Float32Array>();
    int size = info[5].As<Napi::Number>().Int32Value();
    float eps = info[6].As<Napi::Number>().FloatValue();
    std::string modelID = info[7].As<Napi::String>().Utf8Value();
    std::string layerID = info[8].As<Napi::String>().Utf8Value();

    Napi::Float32Array dx = getOrCreateBuffer(env, modelID, layerID+"_dx", size);
    Napi::Float32Array dgamma = getOrCreateBuffer(env, modelID, layerID+"_dgamma", size);
    Napi::Float32Array dbeta = getOrCreateBuffer(env, modelID, layerID+"_dbeta", size);

    float* dY = dy.Data();
    float* input = x.Data();
    float* gamma = Gamma.Data();
    float* dGamma = dgamma.Data();
    float* dBeta = dbeta.Data();
    float* dX = dx.Data();
    float* gammaGrads = weight_grads.Data();
    float* betaGrads = bias_grads.Data();

    // 1. Recompute forward statistics (Mean & Variance)
    float mean = 0.0f;
    
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        mean += input[i];
    }

    mean /= size;

    float variance = 0.0f;
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        const float difference = input[i] - mean;
        variance += difference * difference;
    }

    variance /= size;

    const float stdInv = 1.0f / std::sqrt(variance + eps);

    // 2. Compute normalized values (xHat) and intermediate parameter gradients
    Napi::Float32Array xHat = getOrCreateBuffer(env, modelID, layerID+"_xHat", size);
    float* normalized = xHat.Data();
    float sumDy = 0.0f;
    float sumDyXhat = 0.0f;

    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        normalized[i] = (input[i] - mean) * stdInv;
        
        // Parameter Gradients
        dBeta[i] = dY[i];
        dGamma[i] = dY[i] * normalized[i];

        // Accumulate scalar sums for input gradient equation
        const float dyGamma = dY[i] * gamma[i];
        sumDy += dyGamma;
        sumDyXhat += dyGamma * normalized[i];
    }

    // 3. Compute Input Gradient (dX) using closed-form formula
    const float invSize = 1.0f / static_cast<float>(size);

    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        const float dyGamma = dY[i] * gamma[i];
        dX[i] = stdInv * (dyGamma - sumDy * invSize - normalized[i] * sumDyXhat * invSize);
    }

    // gradient accumulation
    for (int i = 0; i < size; i++) {
        gammaGrads[i] += dGamma[i];
        betaGrads[i] += dBeta[i];
    }


    Napi::Object output = Napi::Object::New(env);
    output.Set("delta", dx);
    output.Set("weightGrads", weight_grads);
    output.Set("biasGrads", bias_grads);

    return output;
}

Napi::Value gradientClippingWrapper(const Napi::CallbackInfo& info) {
    return GradientClipping_CPU(info);
}

Napi::Value LayerNormWrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") {
        return LayerNorm_GPU(info);
    }

    return LayerNorm_CPU(info);
}

Napi::Value LayerNorBackwardmWrapper(const Napi::CallbackInfo& info) {
    if (getComputeBackendType() == "opencl") {
        return LayerNormBackward_GPU(info);
    }
    return LayerNormBackward_CPU(info);
}

void normalizers(Napi::Env env, Napi::Object exports) {
    exports.Set("gradientClipping", Napi::Function::New(env, gradientClippingWrapper));
    exports.Set("computelayerNorm", Napi::Function::New(env, LayerNormWrapper));
    exports.Set("computeLayerNormBackward", Napi::Function::New(env, LayerNorBackwardmWrapper));
}