NVCC = nvcc
TARGET = mandelbrot
SRC = src/mandelbrot.cu

all:
	$(NVCC) -O2 $(SRC) -o $(TARGET)

run:
	./$(TARGET) 1024 1024 500

clean:
	rm -f $(TARGET)
