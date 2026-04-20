#include "radixSortCub.cuh"

#include "../common/benchmark.hpp"
#include "../common/fileLoader.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <memory>

namespace radix {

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

class CubMeasuredSorter final : public MeasuredSorter {
  public:
    ~CubMeasuredSorter() override
    {
      if (start_ != nullptr) {
        cudaEventDestroy(start_);
      }
      if (stop_ != nullptr) {
        cudaEventDestroy(stop_);
      }
      if (d_temp_storage_ != nullptr) {
        cudaFree(d_temp_storage_);
      }
      if (d_out_ != nullptr) {
        cudaFree(d_out_);
      }
      if (d_in_ != nullptr) {
        cudaFree(d_in_);
      }
      if (d_original_ != nullptr) {
        cudaFree(d_original_);
      }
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
      if (!checkCuda(cudaMalloc(&d_in_, count_ * sizeof(std::uint32_t)), "cudaMalloc(d_in)", error)) {
        return false;
      }
      if (!checkCuda(cudaMalloc(&d_out_, count_ * sizeof(std::uint32_t)), "cudaMalloc(d_out)", error)) {
        return false;
      }
      if (!checkCuda(
              cudaMemcpy(d_original_, input.data(), count_ * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
              "cudaMemcpy(host->device original)",
              error)) {
        return false;
      }

      const auto tempStatus = cub::DeviceRadixSort::SortKeys(
          nullptr,
          temp_storage_bytes_,
          d_in_,
          d_out_,
          count_,
          0,
          endBit_);
      if (!checkCuda(tempStatus, "cub::DeviceRadixSort::SortKeys(size query)", error)) {
        return false;
      }

      if (!checkCuda(cudaMalloc(&d_temp_storage_, temp_storage_bytes_), "cudaMalloc(d_temp_storage)", error)) {
        return false;
      }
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
          cudaMemcpy(d_in_, d_original_, count_ * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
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
      const auto sortStatus = cub::DeviceRadixSort::SortKeys(
          d_temp_storage_,
          temp_storage_bytes_,
          d_in_,
          d_out_,
          count_,
          0,
          endBit_);
      if (!checkCuda(sortStatus, "cub::DeviceRadixSort::SortKeys", error)) {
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
          cudaMemcpy(output.data(), d_out_, count_ * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy(device->host result)",
          error);
    }

  private:
    std::uint32_t* d_original_ = nullptr;
    std::uint32_t* d_in_ = nullptr;
    std::uint32_t* d_out_ = nullptr;
    void* d_temp_storage_ = nullptr;
    std::size_t temp_storage_bytes_ = 0;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
    std::uint64_t count_ = 0;
    int endBit_ = 32;
};

} // namespace

void radixSortCub(std::uint32_t* data, std::uint64_t count) {
  if (count < 2) {
    return;
  }

  std::uint32_t* d_in = nullptr;
  std::uint32_t* d_out = nullptr;
  void* d_temp_storage = nullptr;
  std::size_t temp_storage_bytes = 0;

  cudaMalloc(&d_in, count * sizeof(std::uint32_t));
  cudaMalloc(&d_out, count * sizeof(std::uint32_t));

  cudaMemcpy(
      d_in,
      data,
      count * sizeof(std::uint32_t),
      cudaMemcpyHostToDevice);

  cub::DeviceRadixSort::SortKeys(
      nullptr,
      temp_storage_bytes,
      d_in,
      d_out,
      count);

  cudaMalloc(&d_temp_storage, temp_storage_bytes);

  cub::DeviceRadixSort::SortKeys(
      d_temp_storage,
      temp_storage_bytes,
      d_in,
      d_out,
      count);

  cudaMemcpy(
      data,
      d_out,
      count * sizeof(std::uint32_t),
      cudaMemcpyDeviceToHost);

  cudaFree(d_temp_storage);
  cudaFree(d_out);
  cudaFree(d_in);
}

std::unique_ptr<MeasuredSorter> makeRadixSortCubMeasured()
{
  return std::make_unique<CubMeasuredSorter>();
}

} // namespace radix
