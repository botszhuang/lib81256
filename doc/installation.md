---
title: "Installation"
author: "botszhuang"
date: 2026-10-26
---
<[back](../readme.md)>
## Installation 

First, define your workspace directory where you want to install the dependencies. Replace **/path/to/your/workspace** with your actual directory path:
```bash
export WORKSPACE=/path/to/your/workspace
mkdir -p ${WORKSPACE}
cd ${WORKSPACE}
```

### 1. install llvm 
```bash
cd ${WORKSPACE}/

# download
wget <llvm-release-binaries-link>

# decomprss
tar -xvf  <llvm-binary-file> --no-same-owner
mv <llvm-binary-file> ${WORKSPACE}/llvm-bin

# validation
${WORKSPACE}/llvm-bin/bin/mlir-opt --version
```
Note: The LLVM IR release binaries are available [here](https://github.com/llvm/llvm-project/releases) [[1]](#ref1).

### 2. install ccache (optional)
```bash
mkdir -p ${WORKSPACE}/usr/bin
apt-get update && apt-get install -y ccache
cp /usr/bin/ccache ${WORKSPACE}/usr/bin/
```

### 3. create the virtual environment
```bash
python3 -m venv venv

# activate the virtual environment
source venv/bin/activate

# verify it's working
which python
```

### 4. install pygccxml
```bash
# install the CastXML Backend
apt-get update && apt-get install -y castxml
cp -r /usr/share/castxml ${WORKSPACE}/usr/share/
cp -r /usr/bin/castxml ${WORKSPACE}/usr/bin

# install pygccxml in the virtual environment
pip install pygccxml

# verify
python -c "import pygccxml; print(pygccxml.__version__)"
```

### 5. install pybind11
```bash
pip install pybind11
```

### 6. Configure — for cuda runtime
Installing the CUDA runtime from source is required because the official binary lacks **libmlir_cuda_runtime.so**.

```bash
cd /workspace

# download
git clone --depth 1 --branch llvmorg-22.1.5 https://github.com/llvm/llvm-project.git ${WORKSPACE}/llvm-src

# Configure — build ONLY what's needed for cuda runtime
cmake -B ${WORKSPACE}/llvm-src/llvm-cuda-build \
  -S ${WORKSPACE}/llvm-src/llvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DLLVM_TARGETS_TO_BUILD="X86;NVPTX" \
  -DMLIR_ENABLE_CUDA_RUNNER=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -G Ninja

ninja -C ${WORKSPACE}/llvm-src/llvm-cuda-build mlir_cuda_runtime -j$(nproc) 

# Copy the generated library to your LLVM bin directory
cp ${WORKSPACE}/llvm-srcllvm-cuda-build/lib/libmlir_cuda_runtime.so \
   ${WORKSPACE}/llvm-bin/lib/

```
<[back](../readme.md)>

## Reference
- <a id="ref1"></a>[1] LLVM IR Source: [https://github.com/llvm/llvm-project/releases](https://github.com/llvm/llvm-project/releases)
