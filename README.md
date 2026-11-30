# CUDA-Accelerated Mandelbrot Fractal Generator

## Project Overview
This project implements the Mandelbrot fractal generation algorithm using both CPU and GPU computation with CUDA. The GPU version parallelizes pixel calculations across CUDA threads to improve performance.

## Objectives
- Implement Mandelbrot fractal generation on CPU and GPU.
- Use CUDA parallel execution to accelerate calculations.
- Compare execution time at different image resolutions.
- Analyze GPU speedup over CPU execution.

## Technologies
- C++
- CUDA
- Python
- NumPy
- Matplotlib
- Pillow

## Algorithm
Each pixel represents a point in the complex plane. The Mandelbrot iterative equation is applied until the value escapes the radius of 2 or the maximum iteration count is reached.

The CPU implementation processes pixels sequentially, while the GPU implementation uses CUDA threads to process pixels in parallel.

## Benchmark Results

| Resolution | Iterations | CPU (ms) | GPU (ms) | Speedup |
|---|---:|---:|---:|---:|
| 512x512 | 500 | 58.294 | 5.014 | 11.63x |
| 1024x1024 | 500 | 225.888 | 13.245 | 17.05x |
| 1920x1080 | 1000 | 899.111 | 44.940 | 20.01x |
| 3840x2160 | 1000 | 3506.387 | 167.116 | 20.98x |

## Results
The CUDA GPU implementation significantly reduces execution time compared to the CPU implementation. Performance improvement becomes more evident as the workload increases.

## Project Files
- `src/mandelbrot.cu` - CUDA and CPU implementations.
- `results/benchmark.csv` - Benchmark data.
- `results/performance.png` - CPU vs GPU performance chart.
- `results/mandelbrot_cpu.png` - CPU generated fractal.
- `results/mandelbrot_gpu.png` - GPU generated fractal.

## Conclusion
This project demonstrates how CUDA GPU parallelism can accelerate computationally intensive image-generation workloads. The GPU implementation achieved approximately 20.98x speedup for the 4K benchmark in the measured run.


## Execution Environment
- Platform: Google Colab
- GPU: CUDA-enabled GPU provided by Colab
- Compiler: NVIDIA CUDA Compiler (nvcc)
- Optimization: -O2

## Execution Evidence
The benchmark execution log is available in `screenshots/benchmark_log.txt`.
The project includes CPU and GPU generated fractal images and performance measurements across four resolutions.
