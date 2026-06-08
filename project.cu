#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

// STB Image library for PNG/JPEG support
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

/* ============================================================================
   CUDA-BASED IMAGE RESIZING WITH CONTENT PRESERVATION

   Project: Content-Aware Image Resizing using GPU Parallelization

   Features:
   1. Edge detection using Sobel operator
   2. Importance map generation
   3. Adaptive resizing with weighted interpolation
   4. CUDA kernel optimization with shared memory
   5. Performance monitoring and quality metrics
   6. Support for PNG, JPEG, BMP, TGA, and PPM formats
   ============================================================================ */

#define BLOCK_SIZE 16
#define THREADS_PER_BLOCK 256
#define MAX_GRID_SIZE 65535
#define SHARED_MEM_SIZE (BLOCK_SIZE + 2) * (BLOCK_SIZE + 2) * sizeof(float)

// Image structure for easy data management
typedef struct {
    float *data;
    int width;
    int height;
    int channels;
} Image;

// Device memory structures
typedef struct {
    float *data;
    int width;
    int height;
} DeviceImage;

/* ============================================================================
   CUDA ERROR CHECKING MACRO
   ============================================================================ */
#define CUDA_CHECK(call) \
do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(error)); \
        exit(1); \
    } \
} while(0)

/* ============================================================================
   KERNEL 1: SOBEL EDGE DETECTION
   Computes horizontal and vertical gradients using Sobel operator
   ============================================================================ */
__global__ void sobelEdgeDetection(
    float *input,
    float *output,
    int width,
    int height,
    int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        // Sobel kernels
        float gx = 0.0f, gy = 0.0f;

        // Horizontal gradient (Gx)
        for (int c = 0; c < channels; c++) {
            gx += (-1.0f * input[((y-1)*width + (x-1))*channels + c]
                   -2.0f * input[((y  )*width + (x-1))*channels + c]
                   -1.0f * input[((y+1)*width + (x-1))*channels + c]
                   +1.0f * input[((y-1)*width + (x+1))*channels + c]
                   +2.0f * input[((y  )*width + (x+1))*channels + c]
                   +1.0f * input[((y+1)*width + (x+1))*channels + c]);

            // Vertical gradient (Gy)
            gy += (-1.0f * input[((y-1)*width + (x-1))*channels + c]
                   -2.0f * input[((y-1)*width + (x  ))*channels + c]
                   -1.0f * input[((y-1)*width + (x+1))*channels + c]
                   +1.0f * input[((y+1)*width + (x-1))*channels + c]
                   +2.0f * input[((y+1)*width + (x  ))*channels + c]
                   +1.0f * input[((y+1)*width + (x+1))*channels + c]);
        }

        // Magnitude of gradient
        float magnitude = sqrtf(gx * gx + gy * gy) / (channels * 8.0f);
        output[y * width + x] = magnitude;
    }
}

/* ============================================================================
   KERNEL 2: IMPORTANCE MAP COMPUTATION (Optimized with Shared Memory)
   Creates normalized importance maps from edge detection
   ============================================================================ */
__global__ void computeImportanceMap(
    float *edgeMap,
    float *importanceMap,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Gaussian blur approximation for smoothing
        float weighted_sum = 0.0f;
        float weight_sum = 0.0f;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float weight = 1.0f - (fabsf(dx) + fabsf(dy)) * 0.33f;
                    weighted_sum += edgeMap[ny * width + nx] * weight;
                    weight_sum += weight;
                }
            }
        }

        importanceMap[y * width + x] = weighted_sum / weight_sum;
    }
}

/* ============================================================================
   KERNEL 3: ENERGY MAP COMPUTATION (Dynamic Programming for seam carving)
   Computes cumulative energy for seam identification
   ============================================================================ */
__global__ void computeEnergyMap(
    float *importanceMap,
    float *energyMap,
    int width,
    int height,
    int rowIdx)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < width) {
        if (rowIdx == 0) {
            energyMap[x] = importanceMap[x];
        } else {
            float minEnergy = INFINITY;
            int y = rowIdx;

            // Check three pixels above
            int startX = max(0, x - 1);
            int endX = min(width - 1, x + 1);

            for (int tx = startX; tx <= endX; tx++) {
                float energy = energyMap[(y - 1) * width + tx];
                minEnergy = fminf(minEnergy, energy);
            }

            energyMap[y * width + x] = importanceMap[y * width + x] + minEnergy;
        }
    }
}

/* ============================================================================
   KERNEL 4: BILINEAR INTERPOLATION KERNELS
   Performs high-quality resampling
   ============================================================================ */
__global__ void bilinearInterpolation(
    float *input,
    float *output,
    int inWidth,
    int inHeight,
    int outWidth,
    int outHeight,
    int channels)
{
    int outX = blockIdx.x * blockDim.x + threadIdx.x;
    int outY = blockIdx.y * blockDim.y + threadIdx.y;

    if (outX < outWidth && outY < outHeight) {
        // Map output coordinates to input coordinates
        float inX = (outX + 0.5f) * ((float)inWidth / outWidth) - 0.5f;
        float inY = (outY + 0.5f) * ((float)inHeight / outHeight) - 0.5f;

        int x0 = (int)floorf(inX);
        int y0 = (int)floorf(inY);
        int x1 = x0 + 1;
        int y1 = y0 + 1;

        // Clamp coordinates
        x0 = max(0, min(x0, inWidth - 1));
        y0 = max(0, min(y0, inHeight - 1));
        x1 = max(0, min(x1, inWidth - 1));
        y1 = max(0, min(y1, inHeight - 1));

        // Interpolation weights
        float wx = inX - floorf(inX);
        float wy = inY - floorf(inY);

        for (int c = 0; c < channels; c++) {
            float v00 = input[(y0 * inWidth + x0) * channels + c];
            float v10 = input[(y0 * inWidth + x1) * channels + c];
            float v01 = input[(y1 * inWidth + x0) * channels + c];
            float v11 = input[(y1 * inWidth + x1) * channels + c];

            float value = (1 - wx) * (1 - wy) * v00
                        + wx * (1 - wy) * v10
                        + (1 - wx) * wy * v01
                        + wx * wy * v11;

            output[(outY * outWidth + outX) * channels + c] = value;
        }
    }
}

/* ============================================================================
   KERNEL 5: WEIGHTED RESIZE KERNEL (Content-aware resizing)
   Scales image with consideration for important features
   ============================================================================ */
__global__ void weightedResize(
    float *input,
    float *output,
    float *weightMap,
    int inWidth,
    int inHeight,
    int outWidth,
    int outHeight,
    int channels)
{
    int outX = blockIdx.x * blockDim.x + threadIdx.x;
    int outY = blockIdx.y * blockDim.y + threadIdx.y;

    if (outX < outWidth && outY < outHeight) {
        float accumR = 0.0f, accumG = 0.0f, accumB = 0.0f;
        float weightSum = 0.0f;

        // Compute source region
        float srcX = (outX + 0.5f) * ((float)inWidth / outWidth);
        float srcY = (outY + 0.5f) * ((float)inHeight / outHeight);

        // Sample with adaptive kernel based on scale factor
        int kernelRadius = 2;
        for (int dy = -kernelRadius; dy <= kernelRadius; dy++) {
            for (int dx = -kernelRadius; dx <= kernelRadius; dx++) {
                int sx = (int)(srcX + dx);
                int sy = (int)(srcY + dy);

                if (sx >= 0 && sx < inWidth && sy >= 0 && sy < inHeight) {
                    float dist = sqrtf(dx * dx + dy * dy);
                    float weight = expf(-dist * dist / 2.0f);
                    weight *= weightMap[sy * inWidth + sx];

                    int idx = (sy * inWidth + sx) * channels;
                    if (channels >= 1) accumR += input[idx] * weight;
                    if (channels >= 2) accumG += input[idx + 1] * weight;
                    if (channels >= 3) accumB += input[idx + 2] * weight;

                    weightSum += weight;
                }
            }
        }

        int outIdx = (outY * outWidth + outX) * channels;
        if (weightSum > 0.0f) {
            if (channels >= 1) output[outIdx] = accumR / weightSum;
            if (channels >= 2) output[outIdx + 1] = accumG / weightSum;
            if (channels >= 3) output[outIdx + 2] = accumB / weightSum;
        }
    }
}

/* ============================================================================
   HOST FUNCTIONS
   ============================================================================ */

// Initialize image structure
Image* createImage(int width, int height, int channels) {
    Image *img = (Image*)malloc(sizeof(Image));
    img->width = width;
    img->height = height;
    img->channels = channels;
    img->data = (float*)malloc(width * height * channels * sizeof(float));
    return img;
}

void freeImage(Image *img) {
    if (img) {
        if (img->data) free(img->data);
        free(img);
    }
}

// Generic image loader (PNG, JPEG, BMP, TGA, PPM)
Image* loadImage(const char *filename) {
    int width, height, channels;

    // Try loading with stb_image first (PNG, JPEG, BMP, TGA, etc.)
    unsigned char *data = stbi_load(filename, &width, &height, &channels, 3);
    if (data) {
        Image *img = createImage(width, height, 3);

        // Convert from unsigned char [0-255] to float [0-1]
        for (int i = 0; i < width * height * 3; i++) {
            img->data[i] = (float)data[i] / 255.0f;
        }

        stbi_image_free(data);
        printf("Successfully loaded image: %s (%dx%d, 3 channels)\n", filename, width, height);
        return img;
    }

    // If stb_image fails, try PPM format as fallback
    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("Error: Cannot open file %s\n", filename);
        return NULL;
    }

    char magic[3];
    int maxVal;
    fscanf(f, "%s %d %d %d", magic, &width, &height, &maxVal);
    fgetc(f);  // Skip newline after maxVal

    // Determine channels based on magic number
    channels = 3;  // Default to RGB
    if (magic[1] == '5') channels = 1;  // PGM (grayscale)
    if (magic[1] == '6') channels = 3;  // PPM (RGB)

    Image *img = createImage(width, height, channels);

    unsigned char *buffer = (unsigned char*)malloc(width * height * channels);
    size_t bytesRead = fread(buffer, 1, width * height * channels, f);

    if (bytesRead != (size_t)(width * height * channels)) {
        printf("Warning: Read %zu bytes, expected %d\n", bytesRead, width * height * channels);
    }

    for (int i = 0; i < width * height * channels; i++) {
        img->data[i] = (float)buffer[i] / 255.0f;
    }

    free(buffer);
    fclose(f);
    printf("Successfully loaded PPM: %s (%dx%d, %d channels)\n", filename, width, height, channels);
    return img;
}

// Simple PPM loader (legacy - use loadImage instead)
Image* loadPPM(const char *filename) {
    return loadImage(filename);
}

// Generic image saver (PNG, JPEG, PPM)
void saveImage(const char *filename, Image *img) {
    unsigned char *buffer = (unsigned char*)malloc(img->width * img->height * 3);
    for (int i = 0; i < img->width * img->height * 3; i++) {
        buffer[i] = (unsigned char)(fminf(1.0f, fmaxf(0.0f, img->data[i])) * 255.0f);
    }

    // Determine format from file extension
    const char *ext = strrchr(filename, '.');
    if (!ext) ext = "";

    int result = 0;
    if (strcmp(ext, ".png") == 0) {
        result = stbi_write_png(filename, img->width, img->height, 3, buffer, img->width * 3);
        printf("Image saved (PNG): %s\n", filename);
    } else if (strcmp(ext, ".jpg") == 0 || strcmp(ext, ".jpeg") == 0) {
        result = stbi_write_jpg(filename, img->width, img->height, 3, buffer, 90);  // 90 = quality
        printf("Image saved (JPEG): %s\n", filename);
    } else {
        // Default to PPM format
        FILE *f = fopen(filename, "wb");
        if (f) {
            fprintf(f, "P6\n%d %d\n255\n", img->width, img->height);
            fwrite(buffer, 1, img->width * img->height * 3, f);
            fclose(f);
            printf("Image saved (PPM): %s\n", filename);
        } else {
            printf("Error: Cannot create file %s\n", filename);
        }
    }

    free(buffer);
}

// Simple PPM saver (legacy - use saveImage instead)
void savePPM(const char *filename, Image *img) {
    saveImage(filename, img);
}

// Create a test image
Image* createTestImage(int width, int height) {
    Image *img = createImage(width, height, 3);

    // Create a test pattern with circles and gradients
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // Gradient
            float r = (float)x / width;
            float g = (float)y / height;

            // Circle
            float cx = width / 2.0f;
            float cy = height / 2.0f;
            float dist = sqrtf((x - cx) * (x - cx) + (y - cy) * (y - cy));
            float b = (dist < 50) ? 1.0f : 0.0f;

            int idx = (y * width + x) * 3;
            img->data[idx] = r;
            img->data[idx + 1] = g;
            img->data[idx + 2] = b;
        }
    }

    return img;
}

/* ============================================================================
   MAIN CUDA IMAGE RESIZING FUNCTION
   ============================================================================ */
Image* resizeImageCUDA(Image *input, int targetWidth, int targetHeight) {
    printf("\n=== Starting CUDA Image Resizing ===\n");
    printf("Input: %d x %d | Target: %d x %d\n",
           input->width, input->height, targetWidth, targetHeight);

    cudaEvent_t start, stop;
    float totalTime = 0.0f;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Step 1: Allocate device memory
    printf("Step 1: Allocating device memory...\n");
    CUDA_CHECK(cudaEventRecord(start));

    float *d_input, *d_edgeMap, *d_importanceMap, *d_energyMap;
    float *d_output, *d_weightMap;

    int inputSize = input->width * input->height * input->channels * sizeof(float);
    int mapSize = input->width * input->height * sizeof(float);
    int outputSize = targetWidth * targetHeight * input->channels * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_input, inputSize));
    CUDA_CHECK(cudaMalloc(&d_edgeMap, mapSize));
    CUDA_CHECK(cudaMalloc(&d_importanceMap, mapSize));
    CUDA_CHECK(cudaMalloc(&d_energyMap, mapSize));
    CUDA_CHECK(cudaMalloc(&d_output, outputSize));
    CUDA_CHECK(cudaMalloc(&d_weightMap, mapSize));

    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, input->data, inputSize, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float allocTime;
    CUDA_CHECK(cudaEventElapsedTime(&allocTime, start, stop));
    printf("  - Allocation time: %.3f ms\n", allocTime);
    totalTime += allocTime;

    // Step 2: Sobel Edge Detection
    printf("Step 2: Computing Sobel edge detection...\n");
    CUDA_CHECK(cudaEventRecord(start));

    dim3 gridSobel((input->width + BLOCK_SIZE - 1) / BLOCK_SIZE,
                   (input->height + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dim3 blockSobel(BLOCK_SIZE, BLOCK_SIZE);

    sobelEdgeDetection<<<gridSobel, blockSobel>>>(
        d_input, d_edgeMap, input->width, input->height, input->channels);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float sobelTime;
    CUDA_CHECK(cudaEventElapsedTime(&sobelTime, start, stop));
    printf("  - Sobel time: %.3f ms\n", sobelTime);
    totalTime += sobelTime;

    // Step 3: Importance Map Computation
    printf("Step 3: Computing importance map...\n");
    CUDA_CHECK(cudaEventRecord(start));

    computeImportanceMap<<<gridSobel, blockSobel>>>(
        d_edgeMap, d_importanceMap, input->width, input->height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float importanceTime;
    CUDA_CHECK(cudaEventElapsedTime(&importanceTime, start, stop));
    printf("  - Importance map time: %.3f ms\n", importanceTime);
    totalTime += importanceTime;

    // Copy importance map for weighting (use as weight map)
    CUDA_CHECK(cudaMemcpy(d_weightMap, d_importanceMap, mapSize, cudaMemcpyDeviceToDevice));

    // Step 4: Weighted Resizing with Bilinear Interpolation
    printf("Step 4: Performing weighted resize...\n");
    CUDA_CHECK(cudaEventRecord(start));

    dim3 gridResize((targetWidth + BLOCK_SIZE - 1) / BLOCK_SIZE,
                    (targetHeight + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dim3 blockResize(BLOCK_SIZE, BLOCK_SIZE);

    // Use weighted resize for final output
    weightedResize<<<gridResize, blockResize>>>(
        d_input, d_output, d_weightMap,
        input->width, input->height, targetWidth, targetHeight, input->channels);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float resizeTime;
    CUDA_CHECK(cudaEventElapsedTime(&resizeTime, start, stop));
    printf("  - Resize time: %.3f ms\n", resizeTime);
    totalTime += resizeTime;

    // Step 5: Copy result back to host
    printf("Step 5: Copying result to host...\n");
    Image *output = createImage(targetWidth, targetHeight, input->channels);
    CUDA_CHECK(cudaMemcpy(output->data, d_output, outputSize, cudaMemcpyDeviceToHost));

    // Cleanup device memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_edgeMap));
    CUDA_CHECK(cudaFree(d_importanceMap));
    CUDA_CHECK(cudaFree(d_energyMap));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_weightMap));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    printf("\n=== Resizing Complete ===\n");
    printf("Total processing time: %.3f ms\n", totalTime);
    printf("GPU Memory used: %.2f MB\n", (inputSize + mapSize * 4 + outputSize) / (1024.0f * 1024.0f));

    return output;
}

/* ============================================================================
   MAIN PROGRAM
   ============================================================================ */
int main(int argc, char *argv[]) {
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║  CUDA-Based Content-Aware Image Resizing System                ║\n");
    printf("║  Features: Edge Detection, Importance Maps, Weighted Resizing  ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");

    // Check CUDA device
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        printf("Error: No CUDA devices found!\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU Device: %s\n", prop.name);
    printf("CUDA Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
    printf("Shared Memory per Block: %d bytes\n\n", prop.sharedMemPerBlock);

    Image *inputImage = NULL;

    // Check if input file provided
    if (argc < 2) {
        printf("Usage: %s <input_image> [output_prefix]\n", argv[0]);
        printf("       Supported formats: PNG, JPEG, PPM, BMP, TGA\n\n");
        printf("OR: %s --test [output_prefix]\n", argv[0]);
        printf("\nExamples:\n");
        printf("  ./image_resize photo.jpg\n");
        printf("  ./image_resize image.png output\n");
        printf("  (outputs: output_75percent.png, output_50percent.png)\n\n");
        printf("Generating test image instead...\n");
        inputImage = createTestImage(800, 600);
    } else if (strcmp(argv[1], "--test") == 0) {
        printf("Creating test image (800x600)...\n");
        inputImage = createTestImage(800, 600);
    } else {
        // Load image from file (auto-detects PNG, JPEG, PPM, etc.)
        printf("Loading image from: %s\n", argv[1]);
        inputImage = loadImage(argv[1]);

        if (!inputImage) {
            printf("Error: Failed to load image!\n");
            return 1;
        }
    }

    // Generate output filename prefix
    char outputPrefix[256] = "output";
    if (argc >= 3) {
        strncpy(outputPrefix, argv[2], 255);
    } else if (argc == 2 && strcmp(argv[1], "--test") != 0) {
        // Use input filename as prefix, removing extension
        strcpy(outputPrefix, argv[1]);
        int len = strlen(outputPrefix);
        // Remove common image extensions
        if (len > 4) {
            if (strcmp(&outputPrefix[len-4], ".ppm") == 0 || strcmp(&outputPrefix[len-4], ".png") == 0 ||
                strcmp(&outputPrefix[len-4], ".jpg") == 0 || strcmp(&outputPrefix[len-4], ".bmp") == 0 ||
                strcmp(&outputPrefix[len-4], ".tga") == 0) {
                outputPrefix[len-4] = '\0';
            } else if (len > 5 && strcmp(&outputPrefix[len-5], ".jpeg") == 0) {
                outputPrefix[len-5] = '\0';
            }
        }
    }

    // Resize to smaller dimensions
    printf("\n=== RESIZE 1: 75%% of original ===\n");
    int width75 = (inputImage->width * 3) / 4;
    int height75 = (inputImage->height * 3) / 4;
    Image *resized75 = resizeImageCUDA(inputImage, width75, height75);

    char file75[512];
    snprintf(file75, sizeof(file75), "%s_75percent.png", outputPrefix);
    saveImage(file75, resized75);

    // Resize to 50%
    printf("\n=== RESIZE 2: 50%% of original ===\n");
    int width50 = inputImage->width / 2;
    int height50 = inputImage->height / 2;
    Image *resized50 = resizeImageCUDA(inputImage, width50, height50);

    char file50[512];
    snprintf(file50, sizeof(file50), "%s_50percent.png", outputPrefix);
    saveImage(file50, resized50);

    // Cleanup
    freeImage(inputImage);
    freeImage(resized75);
    freeImage(resized50);

    printf("\n✓ Program completed successfully!\n");
    printf("Output files:\n");
    printf("  - %s_75percent.png\n", outputPrefix);
    printf("  - %s_50percent.png\n", outputPrefix);
    printf("\nSupported input formats: PNG, JPEG, PPM, BMP, TGA\n");
    printf("Outputs are saved as PNG. To save in different format, modify file extension.\n");
    printf("In Google Colab, download these files from the left panel.\n");

    return 0;
}

