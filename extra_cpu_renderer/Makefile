# Parallel CPU-only renderer (CS149 asst3 extra credit).
# Builds ./cpuRender from the new sources here plus the unmodified, GL-free
# sources of ../render (scene loader, PPM writer, noise, serial RefRenderer).

EXECUTABLE := cpuRender
RENDER_DIR := ../render
OBJDIR     := objs

CXX      := g++
# -ffp-contract=off: no FMA contraction, so the parallel renderer and the
# reference (compiled with the same flags) perform bit-identical float math.
CXXFLAGS := -O3 -std=c++17 -fopenmp -march=native -ffp-contract=off -Wall -g -I$(RENDER_DIR)
LDFLAGS  := -fopenmp

LOCAL_SRCS  := main.cpp parallelCpuRenderer.cpp
REUSED_SRCS := sceneLoader.cpp ppm.cpp noise.cpp refRenderer.cpp

OBJS := $(addprefix $(OBJDIR)/,$(LOCAL_SRCS:.cpp=.o)) \
        $(addprefix $(OBJDIR)/render_,$(REUSED_SRCS:.cpp=.o))

.PHONY: default clean bench vecreport

# snowsingle reads snow.par from the working directory: link the original.
default: $(EXECUTABLE) snow.par

snow.par:
	ln -sf $(RENDER_DIR)/snow.par snow.par

$(EXECUTABLE): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(OBJDIR)/%.o: %.cpp parallelCpuRenderer.h | $(OBJDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/render_%.o: $(RENDER_DIR)/%.cpp | $(OBJDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR):
	mkdir -p $(OBJDIR)

# Show which loops GCC vectorized in the shading code.
vecreport:
	$(CXX) $(CXXFLAGS) -fopt-info-vec-optimized -c parallelCpuRenderer.cpp -o /dev/null

bench: $(EXECUTABLE)
	./bench.sh

clean:
	rm -rf $(OBJDIR) $(EXECUTABLE) *.ppm snow.par
