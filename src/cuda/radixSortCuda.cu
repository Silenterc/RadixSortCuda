#include "radixSortCuda.cuh"

#include "../common/benchmark.hpp"
#include "../common/fileLoader.hpp"
#include "detail/radixSortCudaDetail.cuh"

#include <memory>
#include <cstdint>

namespace radix
{

  namespace {

    int widthEndBit(const DatasetWidth width)
    {
      switch (width) {
        case DatasetWidth::U8:
          return 8;
        case DatasetWidth::U16:
          return 16;
        case DatasetWidth::U32:
          return 32;
      }
      return 32;
    }

    bool checkCuda(const cudaError_t status, const char* step, std::string& error)
    {
      if (status != cudaSuccess) {
        error = std::string(step) + ": " + cudaGetErrorString(status);
        return false;
      }
      return true;
    }

    class CudaMeasuredSorter final : public MeasuredSorter {
      public:
        ~CudaMeasuredSorter() override
        {
          if (start_ != nullptr) {
            cudaEventDestroy(start_);
          }
          if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
          }
          if (d_original_ != nullptr) {
            cudaFree(d_original_);
          }
          if (d_keys_ != nullptr) {
            cudaFree(d_keys_);
          }
          detail::freeDeviceBuffers(buffers_);
        }

        bool prepare(
            const DatasetSpec& spec,
            const std::vector<std::uint32_t>& input,
            std::string& error) override
        {
          if (input.size() < 2) {
            return true;
          }

          count_ = static_cast<std::uint64_t>(input.size());
          endBit_ = widthEndBit(spec.width);

          if (!checkCuda(cudaMalloc(&d_original_, count_ * sizeof(std::uint32_t)), "cudaMalloc(d_original)", error)) {
            return false;
          }
          if (!checkCuda(cudaMalloc(&d_keys_, count_ * sizeof(std::uint32_t)), "cudaMalloc(d_keys)", error)) {
            return false;
          }
          if (!checkCuda(
                  cudaMemcpy(d_original_, input.data(), count_ * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                  "cudaMemcpy(host->device original)",
                  error)) {
            return false;
          }

          buffers_.numBlocks =
              static_cast<std::size_t>((count_ + detail::Config::kItemsPerBlock - 1) / detail::Config::kItemsPerBlock);
          detail::allocateDeviceBuffers(buffers_, count_);

          if (!checkCuda(cudaEventCreate(&start_), "cudaEventCreate(start)", error)) {
            return false;
          }
          if (!checkCuda(cudaEventCreate(&stop_), "cudaEventCreate(stop)", error)) {
            return false;
          }

          return reset(error);
        }

        bool reset(std::string& error) override
        {
          if (count_ < 2) {
            return true;
          }

          return checkCuda(
              cudaMemcpy(d_keys_, d_original_, count_ * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
              "cudaMemcpy(device->device reset)",
              error);
        }

        bool runMeasured(double& elapsedMs, std::string& error) override
        {
          if (count_ < 2) {
            elapsedMs = 0.0;
            return true;
          }

          if (!checkCuda(cudaEventRecord(start_), "cudaEventRecord(start)", error)) {
            return false;
          }

          try {
            detail::radixSortDevice(d_keys_, count_, endBit_, buffers_);
          } catch (const std::exception& ex) {
            error = ex.what();
            return false;
          }

          if (!checkCuda(cudaGetLastError(), "radixSortDevice launch", error)) {
            return false;
          }
          if (!checkCuda(cudaEventRecord(stop_), "cudaEventRecord(stop)", error)) {
            return false;
          }
          if (!checkCuda(cudaEventSynchronize(stop_), "cudaEventSynchronize(stop)", error)) {
            return false;
          }

          float elapsed = 0.0f;
          if (!checkCuda(cudaEventElapsedTime(&elapsed, start_, stop_), "cudaEventElapsedTime", error)) {
            return false;
          }
          elapsedMs = static_cast<double>(elapsed);
          return true;
        }

        bool fetchResult(std::vector<std::uint32_t>& output, std::string& error) override
        {
          output.assign(static_cast<std::size_t>(count_), 0u);
          if (count_ < 2) {
            return true;
          }

          return checkCuda(
              cudaMemcpy(output.data(), d_keys_, count_ * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
              "cudaMemcpy(device->host result)",
              error);
        }

      private:
        detail::DeviceBuffers buffers_{};
        std::uint32_t* d_original_ = nullptr;
        std::uint32_t* d_keys_ = nullptr;
        cudaEvent_t start_ = nullptr;
        cudaEvent_t stop_ = nullptr;
        std::uint64_t count_ = 0;
        int endBit_ = 32;
    };

  } // namespace

  void radixSortCuda(std::uint32_t* data, std::uint64_t count)
  {
    if (count < 2)
      return;

    std::uint32_t *d_keys;
    cudaMalloc(&d_keys, count * sizeof(std::uint32_t));
    cudaMemcpy(d_keys, data,
               count * sizeof(std::uint32_t),
               cudaMemcpyHostToDevice);
    
    detail::radixSortDevice(d_keys, count);

    cudaMemcpy(data, d_keys,
               count * sizeof(std::uint32_t),
               cudaMemcpyDeviceToHost);

    cudaFree(d_keys);
  }

  std::unique_ptr<MeasuredSorter> makeRadixSortCudaMeasured()
  {
    return std::make_unique<CudaMeasuredSorter>();
  }

}
