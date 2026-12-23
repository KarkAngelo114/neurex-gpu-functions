# Instructions (for AI agents and future contributors)

1. This project is for writing critical code-base for native-bindings for the NeurexJS framework. Maintain clean code and organized files
2. Do not compile locally. If you attempt to compile, error flags will certainly occurs because it some source code uses compiler directives that is not available locally. This project is compiled on Github and runs Github actions immediately on push to compile and produce the 3 binaries.
3. As much as possible, keep the code clean, order, modular, readable and maintainable. Do not write complex code/program that is difficult to understand and maintain. If possible, put comments to be reviewed later and make the terms simple and not so very technical.
4. Reuse available functions that is already implemented. Only create a new one if needed/if a required function is not found/if currently not implemented.
5. Ensure OpenCL kernels are placed in `src/gpu/gpu_context.cpp`. Kernel files are at `src/gpu/kernels`.
6. As much as possible, do not overuse buffer creation. If it's cacheable, cache it.
7. Read and understand `gpu_context.cpp` and `gpu_context.h` about buffers and data store.
8. Weights and biases are accessible via `getWeights()` and `getBiases()` using model and layer ID. Accessing gradients of weights and biases are keyed as `layerID+"_weight_grads"` and `layerID+"_bias_grads` when you use `getOrCreateOpenCLBuffer()` because that's optimizers access gradients (see optimizer_internals.cpp).
9. Refer to other files for reference how to do these and that. 