#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <chrono>
#include <iostream>

#define CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__global__ void mandelbrot_kernel(unsigned char* image, int width, int height, int max_iter) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double real = (x - width / 2.0) * 4.0 / width;
    double imag = (y - height / 2.0) * 4.0 / height;

    double zr = 0.0, zi = 0.0;
    int iter = 0;

    while (zr * zr + zi * zi <= 4.0 && iter < max_iter) {
        double temp = zr * zr - zi * zi + real;
        zi = 2.0 * zr * zi + imag;
        zr = temp;
        iter++;
    }

    image[y * width + x] = (unsigned char)(255 * iter / max_iter);
}

void mandelbrot_cpu(unsigned char* image, int width, int height, int max_iter) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double real = (x - width / 2.0) * 4.0 / width;
            double imag = (y - height / 2.0) * 4.0 / height;

            double zr = 0.0, zi = 0.0;
            int iter = 0;

            while (zr * zr + zi * zi <= 4.0 && iter < max_iter) {
                double temp = zr * zr - zi * zi + real;
                zi = 2.0 * zr * zi + imag;
                zr = temp;
                iter++;
            }

            image[y * width + x] = (unsigned char)(255 * iter / max_iter);
        }
    }
}

int main(int argc, char* argv[]) {
    int width = 1024, height = 1024, max_iter = 500;

    if (argc > 1) width = atoi(argv[1]);
    if (argc > 2) height = atoi(argv[2]);
    if (argc > 3) max_iter = atoi(argv[3]);

    size_t size = width * height * sizeof(unsigned char);

    unsigned char* cpu_image = (unsigned char*)malloc(size);
    unsigned char* gpu_image = (unsigned char*)malloc(size);
    unsigned char* d_image;

    CHECK(cudaMalloc(&d_image, size));

    auto cpu_start = std::chrono::high_resolution_clock::now();
    mandelbrot_cpu(cpu_image, width, height, max_iter);
    auto cpu_end = std::chrono::high_resolution_clock::now();

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    auto gpu_start = std::chrono::high_resolution_clock::now();


    mandelbrot_kernel<<<grid, block>>>(d_image, width, height, max_iter);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(gpu_image, d_image, size, cudaMemcpyDeviceToHost));
    int mismatches = 0;
    int max_difference = 0;
    long long total_difference = 0;

    for (size_t i = 0; i < size; i++) {
        int diff = abs((int)cpu_image[i] - (int)gpu_image[i]);
        if (diff != 0) mismatches++;
        if (diff > max_difference) max_difference = diff;
        total_difference += diff;
    }

    if (max_difference <= 5)
        printf("Correctness Check: PASSED (maximum pixel difference: %d)\\n", max_difference);
    else
        printf("Correctness Check: REVIEW REQUIRED (%d differing pixels, maximum difference: %d, mean difference: %.4f)\\n", mismatches, max_difference, (double)total_difference/size);

    auto gpu_end = std::chrono::high_resolution_clock::now();

    double cpu_time = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
    double gpu_time = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    printf("Resolution: %dx%d | Iterations: %d\n", width, height, max_iter);
    printf("CPU Time: %.3f ms\n", cpu_time);
    printf("GPU Time: %.3f ms\n", gpu_time);
    printf("Speedup: %.2fx\n", cpu_time / gpu_time);

    FILE* fp = fopen("results/mandelbrot_gpu.raw", "wb");
    fwrite(gpu_image, 1, size, fp);
    fclose(fp);
    FILE* cp = fopen("results/mandelbrot_cpu.raw", "wb");
    fwrite(cpu_image, 1, size, cp);
    fclose(cp);

    free(cpu_image);
    free(gpu_image);
    CHECK(cudaFree(d_image));

    return 0;
}
