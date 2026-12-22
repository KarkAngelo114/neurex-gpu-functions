#include <omp.h>

void MatMul(float* x, float* w, float* b, float* outputBufferSource, int inputSize, int outputSize) {

    #pragma omp unroll partial(4)
    for (int i = 0; i < outputSize; i++) {
        outputBufferSource[i] = b[i];
    }

    #pragma omp parrallel for
    for (int i = 0; i < inputSize; i++) {
        const float v = x[i];
        const int offset = i * outputSize;

        #pragma omp unroll partial(4)
        for (int j = 0; j < outputSize; j++) {
            outputBufferSource[j] += v * w[offset + j];
        }
    }
}

void TransposedMatMul(float* x, float* w, float* outputBufferSource, int inputSize, int outputSize) {

    #pragma omp parrallel for
    for (int i = 0; i < inputSize; i++) {
        float sum = 0.0f;
        size_t offset = i * outputSize;

        #pragma omp unroll partial(4)        
        for (size_t j = 0; j < outputSize; j++) {
            sum += w[offset + j] * x[j];
        }

        outputBufferSource[i] = sum;
    }
}

void ElementWiseMul(float* arr1, float* arr2, float* outputBufferSource, int size) {

    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        outputBufferSource[i] = arr1[i] * arr2[i];
    }
}

void transpose2D(float* matrix, int rows, int cols, float* output) {
    #pragma omp parallel for
    for (int r = 0; r < rows; r++) {

        #pragma omp unroll partial(4)
        for (int c = 0; c < cols; c++) {
            output[c * rows + r] = matrix[r * cols + c];
        }
    }
}

void linear_matrix(float* x, float* mat, float* output, int inputSize, int outputSize) {
    #pragma omp unroll partial(4)
    for (int j = 0; j < outputSize; j++) {
        output[j] = 0.0f;
    }

    #pragma omp parallel for
    for (int i = 0; i < inputSize; i++) {
        float v = x[i];
        int rowStart = i * outputSize;

        #pragma omp unroll partial(4)
        for (int j = 0; j < outputSize; j++) {
            output[j] += v * mat[rowStart + j];
        }
    }

}

void scale(float* x, int size, float scalingValue) {
    #pragma omp unroll partial(4)
    for (int i = 0; i < size; i++) {
        x[i] /= scalingValue;
    }
}