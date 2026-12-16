// ONNX Runtime owns the device, stream, tensors and error reporting.
// The driver picks the device image. No workspace allocation.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <cuda.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#include <dlfcn.h>
#define EXPORT __attribute__((visibility("default")))
#endif

#include "scoring.inc"

namespace daecore_cuda {
using Shape = std::vector<int64_t>;
enum class Kind { Positions, Activation, Local, Full };

#ifndef _WIN32
// A manylinux wheel must not link against the build machine's NVIDIA
// driver. Resolve the installed driver once, using the CUDA header's
// versioned symbol names and signatures.
static void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#define CUDA_SYMBOL(symbol) #symbol
#define CUDA_IMPORT(symbol) static const auto symbol = driver ? \
    reinterpret_cast<decltype(&::symbol)>(dlsym(driver, CUDA_SYMBOL(symbol))) : nullptr
CUDA_IMPORT(cuInit);
CUDA_IMPORT(cuDeviceGet);
CUDA_IMPORT(cuDevicePrimaryCtxRetain);
CUDA_IMPORT(cuDevicePrimaryCtxRelease);
CUDA_IMPORT(cuGetErrorName);
CUDA_IMPORT(cuCtxGetCurrent);
CUDA_IMPORT(cuCtxPushCurrent);
CUDA_IMPORT(cuCtxPopCurrent);
CUDA_IMPORT(cuModuleLoadData);
CUDA_IMPORT(cuModuleGetFunction);
CUDA_IMPORT(cuModuleUnload);
CUDA_IMPORT(cuLaunchKernel);
#endif

void require(bool valid) {
    if (!valid) throw std::invalid_argument("Unexpected CUDA scorer tensor or device");
}

void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    throw std::runtime_error(name ? name : "CUDA scorer driver failure");
}

// C++ exceptions must not cross the runtime's C callbacks.
template<class Action>
OrtStatusPtr checked(Action action) noexcept {
    try {
        action();
        return nullptr;
    } catch (const std::exception& e) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
    } catch (...) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, "CUDA scorer failure");
    }
}

struct Program {
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUfunction positions{}, activation{}, normalize{};

    Program() {
        check(cuCtxGetCurrent(&context));
        require(context != nullptr);
        check(cuModuleLoadData(&module, scoring_image));
        try {
            check(cuModuleGetFunction(&positions, module, "positions"));
            check(cuModuleGetFunction(&activation, module, "activation"));
            check(cuModuleGetFunction(&normalize, module, "normalize"));
        } catch (...) {
            cuModuleUnload(module);
            throw;
        }
    }

    ~Program() {
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    }
};

// Try the actual image on the first visible device, the ordinal used by
// the CUDA provider. This checks driver and PTX support before registering
// custom operations, without running a model or allocating any tensors.
bool available() noexcept {
#ifndef _WIN32
    if (!(cuInit && cuDeviceGet && cuDevicePrimaryCtxRetain && cuDevicePrimaryCtxRelease &&
          cuGetErrorName && cuCtxGetCurrent && cuCtxPushCurrent && cuCtxPopCurrent &&
          cuModuleLoadData && cuModuleGetFunction && cuModuleUnload && cuLaunchKernel)) return false;
#endif
    CUdevice device;
    CUcontext context;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS) return false;
    bool ok = false;
    if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
        try {
            Program probe;
            ok = true;
        } catch (...) {
            // The ordinary CUDA graph is still available.
        }
        CUcontext previous;
        if (cuCtxPopCurrent(&previous) != CUDA_SUCCESS) ok = false;
    }
    return cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS && ok;
}

struct Kernel {
    Kind kind;
    std::shared_ptr<Program> program;

    // All layers share the module until the last session using it closes.
    Program& current() {
        static std::mutex lock;
        static std::weak_ptr<Program> loaded;
        std::lock_guard<std::mutex> guard(lock);
        if (!program) {
            program = loaded.lock();
            if (!program) loaded = program = std::make_shared<Program>();
        }
        CUcontext context;
        check(cuCtxGetCurrent(&context));
        require(program->context == context);
        return *program;
    }

    void dispatch(Ort::KernelContext ctx) {
        auto data = ctx.GetInput(0);
        Shape shape = data.GetTensorTypeAndShapeInfo().GetShape();
        bool attention = kind == Kind::Local || kind == Kind::Full;
        require(shape.size() == (attention ? 4 : 3));
        auto batch = shape[0];
        auto length = shape[attention ? 2 : 1];
        require(batch >= 1 && batch <= 16 && length >= 1 && length <= 1153);
        int width = static_cast<int>(length);
        int tokens = static_cast<int>(batch * length);
        auto stream = static_cast<CUstream>(ctx.GetGPUComputeStream());
        auto x = data.GetTensorRawData();
        auto& code = current();

        if (attention) {
            auto mask = ctx.GetInput(1);
            require(shape[1] == 12 && shape[3] == length);
            require(mask.GetTensorTypeAndShapeInfo().GetShape() == Shape{batch, length});
            auto keys = mask.GetTensorRawData();
            auto output = ctx.GetOutput(0, shape).GetTensorMutableRawData();
            int rows = 12 * tokens, local = kind == Kind::Local;
            void* args[] = {&x, &keys, &output, &width, &local, &rows};
            check(cuLaunchKernel(code.normalize, (rows + 3) / 4, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            return;
        }

        require(shape[2] == 2304);
        if (kind == Kind::Activation) {
            shape[2] = 1152;
            auto output = ctx.GetOutput(0, shape).GetTensorMutableRawData();
            void* args[] = {&x, &output};
            check(cuLaunchKernel(code.activation, tokens * 9, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
            return;
        }

        auto cosine = ctx.GetInput(1), sine = ctx.GetInput(2);
        Shape angle{1, 1, length, 64};
        require(cosine.GetTensorTypeAndShapeInfo().GetShape() == angle);
        require(sine.GetTensorTypeAndShapeInfo().GetShape() == angle);
        auto c = cosine.GetTensorRawData(), s = sine.GetTensorRawData();
        Shape heads{batch, 12, length, 64};
        auto q = ctx.GetOutput(0, heads).GetTensorMutableRawData();
        auto k = ctx.GetOutput(1, heads).GetTensorMutableRawData();
        auto v = ctx.GetOutput(2, heads).GetTensorMutableRawData();
        void* args[] = {&x, &c, &s, &q, &k, &v, &width};
        check(cuLaunchKernel(code.positions, tokens * 3, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* context) noexcept {
        return checked([&] { dispatch(Ort::KernelContext(context)); });
    }
};

struct Operator : Ort::CustomOpBase<Operator, Kernel, true> {
    const char* name;
    Kind kind;
    Operator(const char* name, Kind kind) : name(name), kind(kind) {}
    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo*, void** result) const noexcept {
        return checked([&] { *result = new Kernel{kind, {}}; });
    }
    const char* GetName() const { return name; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const {
        return kind == Kind::Positions ? 3 : kind == Kind::Activation ? 1 : 2;
    }
    size_t GetOutputTypeCount() const { return kind == Kind::Positions ? 3 : 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        if (i == 1 && (kind == Kind::Local || kind == Kind::Full))
            return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    }
};

struct Operators {
    Operator positions{"Positions", Kind::Positions}, activation{"Activation", Kind::Activation};
    Operator local{"Local", Kind::Local}, full{"Full", Kind::Full};
    Ort::CustomOpDomain domain{"ai.daecore.ettin"};
    Operators() {
        domain.Add(&positions);
        domain.Add(&activation);
        domain.Add(&local);
        domain.Add(&full);
    }
};
}  // namespace daecore_cuda

extern "C" EXPORT int DaecoreCudaAvailable() noexcept {
    return daecore_cuda::available();
}

extern "C" EXPORT OrtStatusPtr ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api) {
    static std::once_flag init;
    std::call_once(init, [api] { Ort::InitApi(api->GetApi(ORT_API_VERSION)); });
    return daecore_cuda::checked([&] {
        static daecore_cuda::Operators operations;
        Ort::UnownedSessionOptions(options).Add(operations.domain);
    });
}
