#-loop-vectorize
#-scalar-evolution
# make -j$(nproc)


MODULE_NAME=lib81256
SO_NAME := $(MODULE_NAME).so
CUDA_PATH := /usr/local/cuda
CCACHE := ../usr/bin/ccache
LLVM := ../llvm-bin

SRC_PATH := src
OBJ_DIR  := obj
LIB_DIR  := lib

CC := $(CCACHE) $(LLVM)/bin/clang++

CPP_SO_FILE := $(LIB_DIR)/$(SO_NAME)

ALL_SOURCES := $(shell find $(SRC_PATH) -name "*.cpp")
PY_SOURCES := $(filter %_py.cpp, $(ALL_SOURCES))
CPP_SOURCES := $(filter-out %_py.cpp, $(ALL_SOURCES))

PY_OBJECTS := $(patsubst $(SRC_PATH)/%.cpp, $(OBJ_DIR)/%.o, $(PY_SOURCES))
CPP_OBJECTS := $(patsubst $(SRC_PATH)/%.cpp, $(OBJ_DIR)/%.o, $(CPP_SOURCES))

ALL_SRC_DIRS := $(shell find $(SRC_PATH) -type d)
CC_INC := $(addprefix -I,$(ALL_SRC_DIRS)) -I$(OBJ_DIR)

CUDA_INC  := -I$(CUDA_PATH)/include 
CUDA_LIB  := -L$(CUDA_PATH)/lib64 -L$(CUDA_PATH)/lib64/stubs

PYTHON_INC := -I$(shell python3 -c "import sysconfig; print(sysconfig.get_path('include'))") 
PYBIND11_INC := -I$(shell python3 -c "import pybind11; print(pybind11.get_include())")

LLVM_CONFIG := $(LLVM)/bin/llvm-config

CXXFLAGS += $(shell $(LLVM_CONFIG) --cxxflags)  
CXXFLAGS += -frtti -fexceptions
CXXFLAGS += $(CUDA_INC) 
CXXFLAGS += $(PYTHON_INC) 
CXXFLAGS += $(PYBIND11_INC) 
CXXFLAGS += $(CC_INC) 
CXXFLAGS += -std=c++20 -fPIC -Wall 
CXXFLAGS += -pipe -O3 
CXXFLAGS += -DMOD_NAME=$(MODULE_NAME)
CXXFLAGS += -Wno-deprecated-literal-operator
CXXFLAGS += -fopenmp

# original
RAW_LLVM_LDFLAGS := $(shell $(LLVM_CONFIG) --ldflags --libs core support orcjit native linker irreader nvptx passes ipo --system-libs)
# remove .a files
CLEAN_LLVM_LDFLAGS := $(filter-out %.a, $(RAW_LLVM_LDFLAGS))
# final LDFLAGS
LDFLAGS += $(CLEAN_LLVM_LDFLAGS) 
LDFLAGS += $(CUDA_LIB)
LDFLAGS += -lzstd 
LDFLAGS += -fopenmp
LDFLAGS += -fuse-ld=lld
LDFLAGS += -lcuda -lcudart
LDFLAGS += -lm

.PHONY: all clean

all: $(CPP_SO_FILE)

# linked into a shared (.so) library
$(CPP_SO_FILE): $(CPP_OBJECTS) $(PY_OBJECTS)
	@echo "Building C++ Shared Library ($@)..."
	@mkdir -p $(LIB_DIR)
	$(CC) -shared -fPIC -o $@ $^ $(LDFLAGS)

# Pybind11 source
$(PY_OBJECTS): $(OBJ_DIR)/%_py.o : $(SRC_PATH)/%_py.cpp 
	python src/py/generate_bindings.py
	@mkdir -p $(dir $@)
	$(CC) $(CXXFLAGS) -c $< -o $@

# Compile C++ source
$(CPP_OBJECTS): $(OBJ_DIR)/%.o : $(SRC_PATH)/%.cpp
	@mkdir -p $(dir $@)
#$(CXX) $(CXXFLAGS) -fno-rtti -c $< -o $@
	$(CC) $(CXXFLAGS) -c $< -o $@
	
clean:
	@echo "Cleaning up..."
	rm -rf $(OBJ_DIR) $(LIB_DIR) output *.png 

