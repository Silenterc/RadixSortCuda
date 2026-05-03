#include "radixSortCudaDetail.cuh"
#include "../kernels/radixSortCudaKernels.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace radix::detail {
    namespace {
        void checkCudaOrThrow(const cudaError_t status, const char* step) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string(step) + ": " + cudaGetErrorString(status));
            }
        }
    }

    void prefixSumBucketCounts(DeviceBuffers& buffers) {
        const std::size_t metadataCount =
        static_cast<std::size_t>(Config::kRadix) * buffers.numBlocks;
        const auto status = cub::DeviceScan::ExclusiveSum(
            buffers.d_scanTemp,
            buffers.scanTempBytes,
            buffers.d_bucketCounts,
            buffers.d_bucketStarts,
            metadataCount
        );
        checkCudaOrThrow(status, "cub::DeviceScan::ExclusiveSum");
    }

    void allocateDeviceBuffers(DeviceBuffers& buffers, std::size_t count) {
        const std::size_t elementBytes = count * sizeof(std::uint32_t);
        const std::size_t metadataCount =
        static_cast<std::size_t>(Config::kRadix) * buffers.numBlocks;
        const std::size_t metadataBytes = metadataCount * sizeof(std::uint32_t);

        checkCudaOrThrow(cudaMalloc(&buffers.d_stage, elementBytes), "cudaMalloc(d_stage)");
        checkCudaOrThrow(cudaMalloc(&buffers.d_out, elementBytes), "cudaMalloc(d_out)");

        checkCudaOrThrow(cudaMalloc(&buffers.d_bucketCounts, metadataBytes), "cudaMalloc(d_bucketCounts)");
        checkCudaOrThrow(cudaMalloc(&buffers.d_localBucketStarts, metadataBytes), "cudaMalloc(d_localBucketStarts)");
        checkCudaOrThrow(cudaMalloc(&buffers.d_bucketStarts, metadataBytes), "cudaMalloc(d_bucketStarts)");

        const auto sizeQueryStatus = cub::DeviceScan::ExclusiveSum(
            nullptr,
            buffers.scanTempBytes,
            buffers.d_bucketCounts,
            buffers.d_bucketStarts,
            metadataCount
        );
        checkCudaOrThrow(sizeQueryStatus, "cub::DeviceScan::ExclusiveSum(size query)");
        checkCudaOrThrow(cudaMalloc(&buffers.d_scanTemp, buffers.scanTempBytes), "cudaMalloc(d_scanTemp)");
    }

    void freeDeviceBuffers(DeviceBuffers& buffers) {
        cudaFree(buffers.d_scanTemp);
        cudaFree(buffers.d_bucketStarts);
        cudaFree(buffers.d_localBucketStarts);
        cudaFree(buffers.d_bucketCounts);
        cudaFree(buffers.d_out);
        cudaFree(buffers.d_stage);

        buffers.scanTempBytes = 0;
        buffers.numBlocks = 0;
    }

    void radixSortDevice(
        std::uint32_t* d_keys,
        std::size_t count,
        int endBit,
        DeviceBuffers& buffers) {
        if (count < 2) return;
        if (d_keys == nullptr) {
            throw std::runtime_error("radixSortDevice received a null device pointer.");
        }

        const std::uint32_t* current = d_keys;
        // Separate the pass stages
        for (int shift = 0; shift < endBit; shift += Config::kBitsPerPass) {
            // 1. Launch local-sort kernel into buffers.d_stage
            // 2. Launch per-block bucket counts (histogram) kernel + local bucket starts
            blockLocalSortAndComputeCountsKernel<<<buffers.numBlocks, Config::kThreadsPerBlock>>>(
                current, buffers.d_stage, buffers.d_bucketCounts, buffers.d_localBucketStarts, count, shift
            );
            checkCudaOrThrow(cudaGetLastError(), "blockLocalSortAndComputeCountsKernel launch");

            // 3. Prefix-sum the flattened [bucket][block] table
            prefixSumBucketCounts(buffers);

            // 4. Scatter into final pass positions in buffers.d_out
            globalScatterKernel<<<buffers.numBlocks, Config::kThreadsPerBlock>>>(
                buffers.d_stage, buffers.d_localBucketStarts, buffers.d_bucketStarts, buffers.d_out, count, shift
            );
            checkCudaOrThrow(cudaGetLastError(), "globalScatterKernel launch");

            current = buffers.d_out;
        }

        // d_keys is the output
        if (current != d_keys) {
            checkCudaOrThrow(
                cudaMemcpy(d_keys, current, count * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
                "cudaMemcpy(device->device final copy)");
        }
    }

    void radixSortDevice(std::uint32_t* d_keys, std::size_t count) {
        if (count < 2) return;

        DeviceBuffers buffers{};
        // Ceiling division
        buffers.numBlocks = static_cast<size_t>((count + Config::kItemsPerBlock - 1) / Config::kItemsPerBlock);

        allocateDeviceBuffers(buffers, count);

        try {
            radixSortDevice(d_keys, count, 32, buffers);
        } catch (...) {
            freeDeviceBuffers(buffers);
            throw;
        }

        freeDeviceBuffers(buffers);
        return;
    }
}
