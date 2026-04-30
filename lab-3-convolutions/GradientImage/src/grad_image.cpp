#include "gputk.h"
#include "conv2d_gpu.h"
#include "utils.hpp"

#include <opencv2/opencv.hpp>
#include <cmath>

void compute_gradient_image(float *grad_norms, float *img, int width, int height) {
    // sobel filters for x and y direction
    float sobel_x[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    float sobel_y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

    int kernelSize = 3;
    int padding = 1;  // padding of 1 to keep same size output
    int stride = 1;
    int dilation = 1;

    // compute output dimensions - with padding=1, stride=1, dilation=1 and 3x3 kernel
    // the output should be same size as input
    int outputHeight = computeOutputSize(height, kernelSize, padding, stride, dilation);
    int outputWidth = computeOutputSize(width, kernelSize, padding, stride, dilation);

    // allocate memory for gradient images
    float *grad_x = new float[outputWidth * outputHeight];
    float *grad_y = new float[outputWidth * outputHeight];

    // call the gpu convolution kernel for x direction
    convolve2D_gpu(img, sobel_x, grad_x, height, width, kernelSize,
                   outputHeight, outputWidth, padding, stride, dilation);

    // call again for y direction
    convolve2D_gpu(img, sobel_y, grad_y, height, width, kernelSize,
                   outputHeight, outputWidth, padding, stride, dilation);

    // compute gradient magnitude = sqrt(gx^2 + gy^2)
    // also find max value for normalization
    float maxVal = 0.0f;
    for (int i = 0; i < outputWidth * outputHeight; i++) {
        float val = sqrtf(grad_x[i] * grad_x[i] + grad_y[i] * grad_y[i]);
        grad_norms[i] = val;
        if (val > maxVal) {
            maxVal = val;
        }
    }

    // normalize to [0, 1] range and then scale to [0, 255] for image output
    if (maxVal > 0.0f) {
        for (int i = 0; i < outputWidth * outputHeight; i++) {
            grad_norms[i] = (grad_norms[i] / maxVal) * 255.0f;
        }
    }

    delete[] grad_x;
    delete[] grad_y;
}

int main(int argc, char **argv) {
    int width = 0;
    int height = 0;
    int channels = 0;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <input image>\n", argv[0]);
        return 1;
    }

    cv::Mat img = cv::imread(argv[1]);
    channels = img.channels();

    cv::Mat img_grad_norms;

    // Ignore the alpha channel
    if (channels >= 3) {
        channels = 3;
        img.convertTo(img, CV_32FC3);

        // Convert the image to grayscale
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
    } else {
        img.convertTo(img, CV_32FC1);
    }

    // Create a 1-channel image for the gradient image
    img_grad_norms = cv::Mat(img.rows, img.cols, CV_32FC1);

    if (img.empty()) {
        fprintf(stderr, "Error: could not load image %s\n", argv[1]);
        return 1;
    }

    float *data_ptr = reinterpret_cast<float *>(img.data);

    compute_gradient_image(reinterpret_cast<float *>(img_grad_norms.data), data_ptr, img.cols, img.rows);

    // write the gradient image to disk
    cv::imwrite("output.png", img_grad_norms);

    return 0;
}