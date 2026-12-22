#pragma once

/**
 * This function performs the `matrix multiplication`.
 * @param x input buffer pointer
 * @param w matrix buffer pointer
 * @param b vector buffer pointer
 * @param outputBufferSource vector buffer pointer where the calculation of the operation will be written on
 * @param inputSize input size value
 * @param outputSize output size value
 */
void MatMul(float* x, float* w, float* b, float* outputBufferSource, int inputSize, int outputSize);

/**
 * Performs the `transposed matrix multiplication` operation.
 * @param x input buffer pointer
 * @param w matrix buffer pointer
 * @param outputBufferSource vector buffer pointer where the calculation of the operation will be written on
 * @param inputSize input size value
 * @param outputSize output size value
 */
void TransposedMatMul(float* x, float* w, float* outputBufferSource, int inputSize, int outputSize);

/**
 * Performs `element-wise multiplication` operation of two pairs of vector buffer pointer. `Note:` Ensure that the source buffers are equal in length before passing their pointers to avoid `OOB` problems
 * @param arr1 buffer pointer
 * @param arr2 buffer pointer
 * @param outputBufferSource vector buffer pointer where the calculation of the operation will be written on
 * @param size size value for iteration
 */
void ElementWiseMul(float* arr1, float* arr2, float* outputBufferSource, int size);

/**
 * transposed a valid buffer pointer representing a `matrix`
 * @param matrix valid buffer pointer representing a matrix
 * @param rows num rows value
 * @param cols num columns value
 * @param output vector buffer pointer representing a matrix where the transpose operation result will be written on
 */
void transpose2D(float* matrix, int rows, int cols, float* output);

/**
 * A simple dot product matrix multiplication operation. Unlike the `MatMul` operator, this doesn't require a `b` term
 * @param x input vector buffer pointer
 * @param matrix valid buffer pointer representing a matrix
 * @param output vector buffer pointer to write on
 * @param inputSize input size value
 * @param outputSize output size value
 */
void linear_matrix(float* x, float* mat, float* output, int inputSize, int outputSize);

/**
 * scales values in a vector buffer with a `scaling value` in place
 * @param x input vector buffer pointer
 * @param size size value for iteration
 * @param scalingValue scaling value used to scale each element in the vector
 */
void scale(float* x, int size, float scalingValue);