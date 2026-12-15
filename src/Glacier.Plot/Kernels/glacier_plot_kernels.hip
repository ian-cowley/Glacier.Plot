// <copyright file="glacier_plot_kernels.hip" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

extern "C" __global__ void plot_minmax_decimate_fp32(
    const float* __restrict__ xIn,
    const float* __restrict__ yIn,
    float* __restrict__ outX,
    float* __restrict__ outY,
    int32_t totalPoints,
    int32_t targetPixelWidth,
    float bucketSize)
{
    int32_t bucket = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (bucket >= targetPixelWidth) return;

    int32_t start = (int32_t)((float)bucket * bucketSize);
    int32_t end = (int32_t)((float)(bucket + 1) * bucketSize);
    if (end > totalPoints) end = totalPoints;
    if (start >= end) return;

    float minVal = yIn[start];
    float maxVal = minVal;
    int32_t minIdx = start;
    int32_t maxIdx = start;

    for (int32_t i = start + 1; i < end; ++i)
    {
        float v = yIn[i];
        if (v < minVal)
        {
            minVal = v;
            minIdx = i;
        }
        if (v > maxVal)
        {
            maxVal = v;
            maxIdx = i;
        }
    }

    int32_t outIdx = bucket * 2;
    if (minIdx <= maxIdx)
    {
        outX[outIdx] = xIn[minIdx];
        outY[outIdx] = minVal;
        outX[outIdx + 1] = xIn[maxIdx];
        outY[outIdx + 1] = maxVal;
    }
    else
    {
        outX[outIdx] = xIn[maxIdx];
        outY[outIdx] = maxVal;
        outX[outIdx + 1] = xIn[minIdx];
        outY[outIdx + 1] = minVal;
    }
}

extern "C" __global__ void plot_transform_coords_fp32(
    const float* __restrict__ xIn,
    const float* __restrict__ yIn,
    float* __restrict__ xOut,
    float* __restrict__ yOut,
    int32_t n,
    float xMin,
    float yMin,
    float pxPerX,
    float pxPerY,
    float dataLeft,
    float dataBottom)
{
    int32_t baseIdx = (int32_t)((blockIdx.x * blockDim.x + threadIdx.x) * 4u);
    for (int32_t k = 0; k < 4; ++k)
    {
        int32_t idx = baseIdx + k;
        if (idx >= n) break;
        xOut[idx] = fmaf(xIn[idx] - xMin, pxPerX, dataLeft);
        yOut[idx] = dataBottom - (yIn[idx] - yMin) * pxPerY;
    }
}

extern "C" __global__ void plot_lttb_bucket_averages_fp32(
    const float* __restrict__ xIn,
    const float* __restrict__ yIn,
    float* __restrict__ avgX,
    float* __restrict__ avgY,
    int32_t totalPoints,
    int32_t numBuckets,
    float bucketSize)
{
    int32_t b = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= numBuckets) return;

    int32_t start = (int32_t)((float)b * bucketSize);
    int32_t end = (int32_t)((float)(b + 1) * bucketSize);
    if (end > totalPoints) end = totalPoints;
    int32_t count = end - start;
    if (count <= 0)
    {
        avgX[b] = 0.0f;
        avgY[b] = 0.0f;
        return;
    }

    double sumX = 0.0;
    double sumY = 0.0;
    for (int32_t i = start; i < end; ++i)
    {
        sumX += (double)xIn[i];
        sumY += (double)yIn[i];
    }

    avgX[b] = (float)(sumX / (double)count);
    avgY[b] = (float)(sumY / (double)count);
}

extern "C" __global__ void statsviz_kde_evaluate_fp32(
    const float* __restrict__ samples,
    const float* __restrict__ grid,
    float* __restrict__ outDensity,
    int32_t numSamples,
    int32_t numGrid,
    float invH2,
    float normFactor)
{
    int32_t g = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= numGrid) return;

    float gv = grid[g];
    float sum = 0.0f;
    for (int32_t s = 0; s < numSamples; ++s)
    {
        float d = gv - samples[s];
        sum += expf(-(d * d) * invH2);
    }

    outDensity[g] = sum * normFactor;
}

extern "C" __global__ void statsviz_kde2d_evaluate_fp32(
    const float* __restrict__ xSamples,
    const float* __restrict__ ySamples,
    const float* __restrict__ xGrid,
    const float* __restrict__ yGrid,
    float* __restrict__ outDensity,
    int32_t numSamples,
    int32_t nx,
    int32_t ny,
    float invHx2,
    float invHy2,
    float normFactor)
{
    int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t total = nx * ny;
    if (idx >= total) return;

    int32_t gy = idx / nx;
    int32_t gx = idx - gy * nx;
    float gridX = xGrid[gx];
    float gridY = yGrid[gy];

    float sum = 0.0f;
    for (int32_t s = 0; s < numSamples; ++s)
    {
        float dx = gridX - xSamples[s];
        float dy = gridY - ySamples[s];
        sum += expf(-0.5f * (dx * dx * invHx2 + dy * dy * invHy2));
    }

    outDensity[idx] = sum * normFactor;
}
