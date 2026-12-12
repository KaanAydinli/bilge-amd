CXX        ?= g++
ARCH_FLAGS ?= -march=native
CXXFLAGS   ?= -O3 -std=c++20 $(ARCH_FLAGS) -fno-math-errno -fno-trapping-math -funroll-loops -Wall -Wextra -pthread

PREFIX     ?= $(HOME)/.local
BINDIR     ?= $(PREFIX)/bin

HEADERS := model.hpp kernels.hpp gguf.hpp safetensors.hpp threadpool.hpp tokenizer.hpp server.hpp ui.hpp json.hpp

.PHONY: all test install uninstall clean

all: bilge-amd

bilge-amd: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o bilge-amd.new && mv -f bilge-amd.new bilge-amd

test_kernels: test_kernels.cpp kernels.hpp gguf.hpp threadpool.hpp
	$(CXX) $(CXXFLAGS) test_kernels.cpp -o test_kernels

test: test_kernels
	./test_kernels

install: bilge-amd
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 0755 bilge-amd "$(DESTDIR)$(BINDIR)/bilge-amd"
	install -m 0755 bilge "$(DESTDIR)$(BINDIR)/bilge"
	@echo "Installed bilge-amd and bilge to $(DESTDIR)$(BINDIR)"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/bilge-amd" "$(DESTDIR)$(BINDIR)/bilge"

clean:
	rm -f bilge-amd bilge-amd.new test_kernels
