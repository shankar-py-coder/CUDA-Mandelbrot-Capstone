#!/bin/bash
set -e

nvcc -O2 src/mandelbrot.cu -o mandelbrot

echo "Running Mandelbrot benchmark..."
./mandelbrot 1024 1024 500
